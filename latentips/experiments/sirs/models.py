import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial

from einops import rearrange
from latentips.core.utils import tensor_slice

from .graph_utils import extract_graph_features
from latentips.experiments.sirs.graph_transformer import GraphTransformer, TwistGraphTransformer

class TwistModel(nn.Module):
	def __init__(self, n_future_obs, s, cov_dim, hidden_dims, hidden_mlp_dims, n_layers, tag=False):
		super().__init__()
		# States 0, 1, 2 are S, I, R, state 3 is the masking state,
		# state 4 is for the initial distribution, state 5 is for the last
		# observation
		node_emb_dim = int(hidden_dims['dx'] / 4)

		self.node_embedder = nn.Linear(s + 3, node_emb_dim)
		self.x_next_embedder = nn.Embedding(s + 3, node_emb_dim)

		input_dims = {
			'X': node_emb_dim + cov_dim + 6 + (node_emb_dim+1)*n_future_obs,
			'y': 1 + n_future_obs + 11
		}

		self.twist_network = TwistGraphTransformer(
			out_dim=s, n_layers=n_layers, input_dims=input_dims, 
			hidden_mlp_dims=hidden_mlp_dims, hidden_dims=hidden_dims, use_time=True
		)
		self.score_network = TwistGraphTransformer(
			out_dim=s, n_layers=n_layers, input_dims=input_dims, 
			hidden_mlp_dims=hidden_mlp_dims, hidden_dims=hidden_dims, use_time=True
		)

		self.n_future_obs = n_future_obs
		self.s = s
		self.tag = tag

	@staticmethod
	def _get_mask(zt: torch.Tensor, custom_mask: torch.Tensor) -> torch.Tensor:
		"""Get mask tensor for rate matrix"""
		if isinstance(custom_mask, torch.Tensor):
			return custom_mask.float().expand(zt.shape[:-1] + (zt.shape[-1], zt.shape[-1]))
		elif callable(custom_mask):
			return custom_mask(zt)
		else:
			return None

	def get_inputs(self, t, zt, context):
		b, n, _ = zt.shape
		A = context['adj_matrix']
		t_next = context['t_next']
		x_next = rearrange(context['x_next'], '... t n -> ... n t')

		if x_next.shape[-1] > self.n_future_obs:
			x_next = x_next[..., :self.n_future_obs]
			t_next = t_next[..., :self.n_future_obs]

		t_next_expanded = t_next.unsqueeze(1).expand(-1, n, -1)
		cov = context['node_features']

		with torch.no_grad():
			node_extras, global_extras = extract_graph_features(A)

		if zt.shape[-1] == self.s:
			# Pad three more dimensions with zeros
			zt = F.pad(zt, (0, 3), value=0) # [b, n, s+3]
		zt_emb = self.node_embedder(zt.float())

		x_next_emb = [self.x_next_embedder(x_next[...,i].to(torch.long)) for i in range(self.n_future_obs)]
		x_next_emb = torch.cat(x_next_emb, dim=-1)

		X = torch.cat([zt_emb, cov, node_extras, x_next_emb, t_next_expanded], dim=-1)
		y = torch.cat([t.unsqueeze(-1), t_next, global_extras], dim=-1)
		return X, A, y, t
	
	def forward(self, t, zt, context):
		"""
		Computes log_twist. 
		"""
		X, A, y, t_out = self.get_inputs(t, zt, context)
		encoder_output = self.twist_network(X, A, y, t_out)
		if isinstance(encoder_output, tuple):
			_, log_twist = encoder_output
		else:
			log_twist = encoder_output
		return log_twist
	
	# @torch.no_grad()
	def log_score(self, t, zt, context):
		b, n, _ = zt.shape
		is_initial = torch.any(zt.argmax(dim=-1) == 4)
		
		if self.tag and not is_initial:
			# Temporarily enable gradients to compute the score, but the operation
			# as a whole will not be part of the outer computation graph.
			with torch.enable_grad():
				zt.requires_grad_(True)
				# Call the forward method to get the twist
				log_twist = self.forward(t, zt, context)
				grad_twist = torch.autograd.grad(
					outputs=log_twist.sum(),
					inputs=zt,
				)[0]
			
			log_score = grad_twist - (grad_twist * zt).sum(dim=-1, keepdim=True)

		else:
			X, A, y, t_out = self.get_inputs(t, zt, context)
			log_score, _ = self.score_network(X, A, y, t_out)
			if not is_initial:
				batch_idx = torch.arange(b, device=zt.device).unsqueeze(1).repeat(1, n)
				node_idx = torch.arange(n, device=zt.device).unsqueeze(0).repeat(b, 1)
				log_score[batch_idx, node_idx, zt.argmax(dim=-1).long()] = torch.zeros(b, n, device=zt.device)
		return log_score

	def log_score_and_twist(self, t, zt, context):
		"""
		Convenience method to get both score and twist.
		"""
		# Get twist from the forward pass
		log_twist = self.forward(t, zt, context)
		# Get score
		log_score = self.log_score(t, zt, context)
		return log_score, log_twist

	def get_unnorm_x_given_z0(self, context):
		b, n = context['x_next'][:,0].shape
		zt_placehold = 4*torch.ones(b, n, device=context['x_next'][:,0].device)
		zt_placehold = F.one_hot(zt_placehold.long(), num_classes=self.s+3).float()
		t0 = torch.zeros(b, device=context['x_next'][:,0].device)
		return self.log_score(t0, zt_placehold, context)
		 
class SIRModel(nn.Module):
	def __init__(self, params_init):
		super().__init__()
		self.log_alpha0 = nn.Parameter(torch.log(torch.tensor(params_init[0])))
		self.log_alpha1 = nn.Parameter(torch.log(torch.tensor(params_init[1])))
		self.log_beta = nn.Parameter(torch.log(torch.tensor(params_init[2])))
		self.log_gamma = nn.Parameter(torch.log(torch.tensor(params_init[3])))

	def forward(self, t, zt, context):
		"""
		Compute all possible transition log rates for each node.
		
		R^i(S -> I) = alpha0 + sum_{j \in N(i)} w_{ij} * I_j,  w_{ij} = < x_i, alpha_v x_j > 
		R^i(I -> R) = beta
		R^i(R -> S) = gamma
		
		"""
		adj_matrix, node_feature = context['adj_matrix'], context['node_features']
		state = zt.argmax(dim=-1)
		I = (state == 1)
		
		normalized_feature = node_feature / node_feature.norm(dim=-1, keepdim=True)
		cos_similarity = torch.einsum('bij,bkj->bik', normalized_feature, normalized_feature)
		features = torch.sigmoid(cos_similarity) * (adj_matrix - torch.eye(zt.shape[1], device=zt.device)) * I.float().unsqueeze(-2)
		
		alpha0, alpha1 = torch.exp(self.log_alpha0), torch.exp(self.log_alpha1)
		infection_base_rate = alpha0 + alpha1 * features.sum(-1)
		infection_rates = infection_base_rate
		
		log_recovery_rates = self.log_beta * torch.ones(zt.shape[:-1], device=zt.device)
		log_immunity_loss_rates = self.log_gamma * torch.ones(zt.shape[:-1], device=zt.device)
		
		# fill with -inf
		log_rates = torch.full(zt.shape[:-1] + (3, 3), float('-inf'), device=zt.device)
		log_rates[..., 0, 1] = infection_rates.log()
		log_rates[..., 1, 2] = log_recovery_rates
		log_rates[..., 2, 0] = log_immunity_loss_rates

		# index local rates with zt (one hot)
		idx_local_log_rates = tensor_slice(log_rates, zt)
		return idx_local_log_rates
	
class InitialDistribution(nn.Module):
	def __init__(self, s):
		super().__init__()
		self.s = s
		# p_i for i = 1, ..., s
		self.logit_p0 = nn.Parameter(torch.zeros(s, dtype=torch.float32))

	def forward(self, context):
		b, n, *_ = context['node_features'].shape
		out = self.logit_p0.unsqueeze(0).unsqueeze(0).expand(b, n, -1) # [b, n, s]
		return out

class GaussianDecoder(nn.Module):
	def __init__(self, sigma_init):
		super().__init__()
		self.log_std = nn.Parameter(torch.tensor(np.log(sigma_init)))
		
	def forward(self, zt):
		"""
		zt: [batch, seq_len, n_proc]
		Returns:
			mean: [batch, seq_len, data_dim]
			sigma: scalar (0.1)
		"""
		# Use z_sample as mean directly
		mean = zt.argmax(dim=-1).float()
		# Fixed diagonal covariance
		log_std = self.log_std * torch.ones_like(mean)
		
		return mean, log_std
	
	def get_reconstruction_loss(self, x_target, zt,):
		"""
		Gaussian log-likelihood with diagonal covariance
		"""
		mean, log_std = self(zt)
		nll = nn.functional.gaussian_nll_loss(
			mean, x_target, var=torch.exp(log_std)**2, reduction='none'
			)
		return nll.sum(dim=tuple(range(1, nll.dim())))
		
	def sample(self, zt):
		"""Sample from diagonal Gaussian"""
		mean, log_std = self(zt)
		eps = torch.randn_like(mean)
		return mean + eps * torch.exp(log_std)

class BernoulliDecoder(nn.Module):
	def __init__(self, l_init, log_delta=-45.):
		super().__init__()
		# logit represents the probability of masking after sigmoid
		self.logit = nn.Parameter(torch.tensor(l_init))
		self.log_delta = log_delta  # delta is small probability for other classes
		
	def forward(self, zt):
		"""
		zt: [batch, seq_len, n_proc]
		Returns:
		mask_prob: [batch, seq_len] - probability of masking (being unobserved)
		states: [batch, seq_len] - most likely states
		"""
		# Extract the most likely state for each position
		states = zt.argmax(dim=-1)
		# Return probability of masking
		mask_prob = torch.sigmoid(self.logit) * torch.ones_like(states, dtype=torch.float32)
		return mask_prob, states
		
	def get_pr_field(self, x_target, zt,):
		"""
		Categorical log-likelihood for the masking process with error handling
		x_target: [batch, seq_len] - actual states
		zt: [batch, seq_len, n_proc] - predicted latent states
		mask: [batch, seq_len] - optional additional mask
		"""
		# Get masking probabilities and predicted states
		mask_prob, states = self(zt)
		obs_prob = 1 - mask_prob  # Probability of being observed
		
		# Create categorical distribution:
		# - Probability p for mask token (3)
		# - Probability (1-p)*(1-delta*(num_classes-1)) for the predicted state
		# - Probability (1-p)*delta for each other state
		# print('states: ',states[0])
		# First, determine which values match the predicted states
		matches_prediction = (x_target == states.float())
		# print('target: ',x_target[0])
		# print('matches: ',matches_prediction[0])
		# Determine which values are masked (=3)
		is_masked = (x_target == 3)
		# print('masked:/ ',is_masked[0])
		# All other cases: observed but doesn't match prediction
		is_error = ~(matches_prediction | is_masked)
		## Calculate log probabilities for each case
		num_classes = zt.size(-1)  # Number of possible states excluding mask
		# Log prob for correct predictions: log((1-p) * (1 - delta*(num_classes-1)))
		correct_prob = torch.log(obs_prob) + np.log(1 - np.exp(self.log_delta) * (num_classes - 1))
		# Log prob for masked values: log(p)
		masked_prob = torch.log(mask_prob)
		# Log prob for errors: log((1-p) * delta)
		error_prob = self.log_delta + torch.log(obs_prob) 
		
		# Combine log probabilities based on the actual observation
		log_prob = torch.zeros_like(x_target)
		log_prob = torch.where(matches_prediction, correct_prob, log_prob)
		log_prob = torch.where(is_masked, masked_prob, log_prob)
		log_prob = torch.where(is_error, error_prob, log_prob)
		return log_prob
	
	def log_p_x_given_zt(self, x_target, zt,):
		log_prob = self.get_pr_field(x_target, zt)
		# Sum over all dimensions except batch
		return log_prob.sum(dim=tuple(range(1, log_prob.dim())))
		
	def sample(self, zt):
		"""
		Sample masked observations based on zt
		zt: [batch, seq_len, n_proc] - latent states
		Returns:
		sampled_x: [batch, seq_len] - sampled observations with masking
		"""        
		# Sample observation mask (1=observed, 0=masked)
		prob, states = self(zt)
		observation_mask = torch.bernoulli(prob)
		
		# Create masked output: use state values where observed, use 3 (mask token) where masked
		sampled_x = torch.where(
			observation_mask.bool(),
			torch.full_like(states, 3, dtype=torch.float32),
			states.float(),
		)
		
		return sampled_x
	


class MLPAggregator(nn.Module):
	"""
	Aggregator implementing the rho function (rho: R^m -> R+).
	Takes feature vectors [..., m] and applies an MLP to output [..., 1].
	The summation part of the original aggregator is now handled in TwistNet.
	"""
	def __init__(self, in_dim: int, h_dim: int, L: int):
		super().__init__()
		# Renamed in_dim to m for clarity, matching the paper's notation
		m = in_dim 
		layers = [
			# Normalize the input to the MLP
			nn.LayerNorm(m), # Normalize the input features
			nn.Linear(m, h_dim), nn.ReLU()]
		for _ in range(L):
			layers += [nn.Linear(h_dim, h_dim), nn.ReLU()]
		layers.append(nn.Linear(h_dim, 1))
		self.mlp = nn.Sequential(*layers)

	def forward(self, features: torch.Tensor) -> torch.Tensor:
		"""
		Applies the MLP (rho function).
		Args:
			features (torch.Tensor): Input features of shape [..., m]
		Returns:
			torch.Tensor: Output of shape [..., 1] (or [...] after squeeze)
		"""
		# features: [..., m]
		output = self.mlp(features) # [..., 1]
		return output.squeeze(-1)   # [...,] - Squeeze the last dimension

class TwistNet(nn.Module):
	"""
	Base model implementing the efficient parameterization:
	  - encoder (context head Phi): (t, zt_input, context) -> h of shape [B, d, S, feat]
									(Note: zt_input might not be needed by encoder
									 if context contains all necessary info)
	  - aggregator (rho function): (features [..., feat]) -> [...,] (positive scalar)

	Provides efficient forward (psi_t(z)) and forward_all_flips_efficient (Psi_t(z)).
	"""
	def __init__(self, encoder: nn.Module, aggregator: nn.Module):
		super().__init__()
		self.encoder = encoder # Acts as the context head Phi_t
		self.aggregator = aggregator # Acts as the function rho

	def _get_phi_embeddings(self, t: torch.Tensor, zt: torch.Tensor, context) -> torch.Tensor:
		"""
		Runs the encoder to get the embeddings for all possible states (v) at each position (i).
		This represents Phi_t(e_t, c_t).

		Args:
			t (torch.Tensor): Time tensor.
			zt (torch.Tensor): Current state tensor [B, d, S] (one-hot) or [B, d] (indices).
								Might not be directly used by encoder if context is sufficient.
			context: Contextual information.

		Returns:
			torch.Tensor: Embeddings h of shape [B, d, S, feat] (representing Phi_t).
						  Where S is the number of states (|V|) and feat is the embedding dim (m).
		"""
		h = self.encoder(t=t, zt=zt, context=context) # [B, d, S, feat]
		return h 

	def _select_current_embeddings(self, h: torch.Tensor, zt_one_hot: torch.Tensor) -> torch.Tensor:
		"""
		Selects the embeddings corresponding to the current state zt.
		Represents selecting Phi_t(e_t, c_t)_{[i, z^i]} for all i.

		Args:
			h (torch.Tensor): All embeddings Phi_t, shape [B, d, S, feat].
			zt_one_hot (torch.Tensor): Current state one-hot encoded, shape [B, d, S].

		Returns:
			torch.Tensor: Selected embeddings, shape [B, d, feat].
		"""
		# h: [B, d, S, feat], zt_one_hot: [B, d, S]
		# Add dimension for features and multiply, then sum over S dimension
		selected = (zt_one_hot.unsqueeze(-1) * h).sum(dim=2)  # [B, d, feat]
		return selected

	def forward(self, t: torch.Tensor, zt: torch.Tensor, context) -> torch.Tensor:
		"""
		Computes psi_t(z) = rho( Sum_i Phi_t(e_t, c_t)_{[i, z^i]} ) efficiently.

		Args:
			t (torch.Tensor): Time tensor.
			zt (torch.Tensor): Current state tensor [B, d, S] (one-hot) or [B, d] (indices).
								Needs to be converted to one-hot if necessary.
			context: Contextual information.

		Returns:
			torch.Tensor: Output twist value psi_t(z), shape [B,].
		"""
		# 1. Get all embeddings Phi_t from the encoder
		#    The specific implementation (like SIRTwistNet) handles the actual call and reshaping
		h = self._get_phi_embeddings(t, zt, context) # [B, d, S, feat]

		# Ensure zt is one-hot [B, d, S] (assuming S is the number of states)
		B, d, S, feat = h.shape
		if zt.dim() == 2 and zt.dtype == torch.long: # Shape [B, d] indices
			zt_one_hot = F.one_hot(zt, num_classes=S).float() # [B, d, S]
		elif zt.dim() == 3 and zt.shape[2] == S: # Already one-hot [B, d, S]
			zt_one_hot = zt.float()
		else:
			raise ValueError(f"Unsupported zt shape or type: {zt.shape}, {zt.dtype}")

		# 2. Select embeddings corresponding to the current state zt
		selected = self._select_current_embeddings(h, zt_one_hot) # [B, d, feat]

		# 3. Sum the selected embeddings across the position dimension 'd' (Sum_i)
		S_t = selected.sum(dim=1)  # [B, feat] - Represents the argument for rho

		# 4. Apply the aggregator function rho
		psi_t_z = self.aggregator(S_t / d) # [B,]
		return psi_t_z
	
	def log_score_num(self, t: torch.Tensor, zt: torch.Tensor, context) -> torch.Tensor:
		"""
		Computes psi_t(z^{i->v}) for all i, v efficiently using the formula:
		psi_t(z^{i->v}) = rho( S_t(z) + Phi_t(e_t, c_t)_{[i, v]} - Phi_t(e_t, c_t)_{[i, z^i]} )

		Args:
			t (torch.Tensor): Time tensor.
			zt (torch.Tensor): Current state tensor [B, d, S] (one-hot) or [B, d] (indices).
			context: Contextual information.

		Returns:
			torch.Tensor: Output twist values Psi_t(z), shape [B, d, S].
						  Where Psi_t(z)[b, i, v] = psi_t(z^{i->v}) for batch element b.
		"""
		# 1. Get all embeddings Phi_t from the encoder
		h = self._get_phi_embeddings(t, zt, context) # [B, d, S, feat]
		B, d, S, feat = h.shape

		# Ensure zt is one-hot [B, d, S]
		if zt.dim() == 2 and zt.dtype == torch.long: # Shape [B, d] indices
			zt_one_hot = F.one_hot(zt, num_classes=S).float() # [B, d, S]
		elif zt.dim() == 3 and zt.shape[2] == S: # Already one-hot [B, d, S]
			zt_one_hot = zt.float()
		else:
			raise ValueError(f"Unsupported zt shape or type: {zt.shape}, {zt.dtype}")

		# 2. Select embeddings corresponding to the current state zt: Phi_t(...)_{[i, z^i]}
		selected = self._select_current_embeddings(h, zt_one_hot) # [B, d, feat]

		# 3. Calculate the base sum S_t(z) = Sum_j Phi_t(...)_{[j, z^j]}
		S_t = selected.sum(dim=1)  # [B, feat]

		# 4. Prepare tensors for the efficient calculation formula
		#    psi_t(z^{i->v}) = rho( S_t(z) + h[b, i, v] - selected[b, i] )
		# Need to broadcast S_t and selected to match h's dimensions [B, d, S, feat]

		S_t_expanded = S_t.unsqueeze(1).unsqueeze(2) # [B, 1, 1, feat] -> Ready for broadcasting
		h_iv = h                                     # [B, d, S, feat] -> Represents Phi_t(...)_{[i, v]}
		selected_i = selected.unsqueeze(2)           # [B, d, 1, feat] -> Represents Phi_t(...)_{[i, z^i]}

		# 5. Calculate the argument for rho for all flips in parallel
		rho_argument = (S_t_expanded + h_iv - selected_i) / d # [B, d, S, feat] via broadcasting

		# 6. Apply the aggregator function rho to all arguments
		# The aggregator expects [..., feat] and outputs [...,]
		psi_t_z_iv = self.aggregator(rho_argument) # [B, d, S]
		return psi_t_z_iv
		

	def log_score(self, t: torch.Tensor, zt: torch.Tensor, context) -> torch.Tensor:
		B, d, S = zt.shape

		# Ensure zt is one-hot [B, d, S]
		if zt.dim() == 2 and zt.dtype == torch.long: # Shape [B, d] indices
			zt_one_hot = F.one_hot(zt, num_classes=S).float() # [B, d, S]
		elif zt.dim() == 3 and zt.shape[2] == S: # Already one-hot [B, d, S]
			zt_one_hot = zt.float()
		else:
			raise ValueError(f"Unsupported zt shape or type: {zt.shape}, {zt.dtype}")

		psi_t_z_iv = self.log_score_num(t, zt, context) # [B, d, S]
		# Get log twist at z and broadcast to match the shape psi_t_z_iv
		psi_t_z = (zt_one_hot * psi_t_z_iv)[:, 0].sum(1) # [B,]
		psi_t_z = psi_t_z.unsqueeze(1).unsqueeze(2) # [B, 1, 1] for broadcasting

		return psi_t_z_iv - psi_t_z


class SIRTwistNet(TwistNet):
	"""
	SIR-specific TwistNet adapting the efficient parameterization:
	  - Embeds node states.
	  - Constructs graph inputs.
	  - Calls the base TwistNet's efficient forward methods.
	  - The encoder (GraphTransformer) must output [B, d, S * feat] which is
		then rearranged to [B, d, S, feat] to represent Phi_t.
	"""
	def __init__(self, n_future_obs, s, cov_dim, hidden_dims, hidden_mlp_dims, n_layers):
		self.s = s # Number of states (|V|)
		node_embed = nn.Embedding(self.s + 3, hidden_dims['dx']) # Embedding for S,I,R + mask, init, last

		# Calculate input dimension for GraphTransformer
		# hidden_dims['dx'] is the desired feature dimension 'feat' or 'm'
		feat_dim = hidden_dims['dx']
		input_dims = {
			'X': (feat_dim + 1) * n_future_obs + cov_dim + 6, # +1 for time embedding per obs
			'y': 1 + n_future_obs + 11 # Global features dim
		}

		# The encoder (GraphTransformer) output dimension needs to be d * S * feat
		# However, GraphTransformer likely outputs per node (d), so its out_dim
		# should represent S * feat.
		encoder = GraphTransformer(
			out_dim=self.s * feat_dim, # Output S*feat per node/position 'd'
			n_layers=n_layers,
			input_dims=input_dims,
			hidden_mlp_dims=hidden_mlp_dims,
			hidden_dims=hidden_dims,
			use_time=False # time is given as global feature
		)
		
		# The aggregator (rho) takes input of size feat_dim (m)
		aggregator = MLPAggregator(
			in_dim=feat_dim, # Input dimension m = feat_dim
			h_dim=feat_dim,  # Hidden dimension in MLP
			L=2              # Number of hidden layers in MLP
		)

		super().__init__(encoder, aggregator)

		# This MLP seems separate, perhaps for initial state distribution? Retained for now.
		self.initial_dist_mlp = nn.Sequential(
			nn.Linear(feat_dim, feat_dim),
			nn.ReLU(),
			nn.Linear(feat_dim, 1)
		)

		self.node_embedder = node_embed
		self.n_future_obs = n_future_obs
		# self.s is already defined above

	def get_inputs(self, t, context):
		"""Prepares inputs for the GraphTransformer encoder."""
		b, _, n = context['x_next'].shape # b=batch, _=time, n=nodes (d)
		A = context['adj_matrix']
		t_next = context['t_next'][..., :self.n_future_obs]
		x_next = rearrange(context['x_next'], 'b t n -> b n t') # [B, d, T_future]
		
		# Ensure correct number of future obs are used
		if x_next.shape[-1] > self.n_future_obs:
			x_next = x_next[..., :self.n_future_obs]
			# t_next should already be sliced correctly, but double check
			if t_next.shape[-1] > self.n_future_obs:
				t_next = t_next[..., :self.n_future_obs]
		elif x_next.shape[-1] < self.n_future_obs:
			# Handle cases with fewer observations if necessary (e.g., padding)
			# This depends on expected data format
			pass
		
		cov = context['node_features'] # [B, d, cov_dim]
		node_extras, global_extras = extract_graph_features(A) # Assuming shapes [B, d, 6], [B, 11]

		# Embed discrete states (S, I, R) for future observations
		# Assuming x_next contains integer states 0, 1, ..., s-1
		# Embedding dim is hidden_dims['dx'] (feat_dim)
		x_emb_list = []
		for i in range(x_next.shape[-1]): # Iterate through available future steps
			x_emb_list.append(self.node_embedder(x_next[..., i].long()))
		
		# If fewer obs than n_future_obs, handle potential shape mismatch
		# (e.g. pad embeddings or adjust downstream expectations)
		# For simplicity, assuming x_next always provides n_future_obs after slicing/padding
		
		x_emb = torch.cat(x_emb_list, dim=-1) # [B, d, n_future_obs * feat_dim]

		# Prepare time features
		t_next_node = t_next.unsqueeze(1).expand(-1, n, -1) # [B, d, n_future_obs]
		
		# Concatenate node features: embeddings, time, covariates, graph features
		# Need feat_dim for each embedding, 1 for each time -> (feat_dim+1)*n_future_obs
		x = torch.cat([x_emb, t_next_node, cov, node_extras], dim=-1)

		# Concatenate global features: current time, future times, graph features, SIR params
		y = torch.cat([t.unsqueeze(-1), t_next, global_extras,], dim=-1)
		return x, A, y, t # Return t as t0 for encoder if needed

	def get_unnorm_x_given_z0(self, context):
		b, n = context['x_next'][:,0].shape
		t0 = torch.zeros(b, device=context['x_next'][:,0].device)
		x, A, y, t0 = self.get_inputs(t0, context)
		h = self.encoder(x, A, y, t0) 
		h = rearrange(h, 'b d (s f) -> b d s f', s=self.s)
		logit_q0 = self.initial_dist_mlp(h).squeeze(-1)
		return logit_q0

	def _get_phi_embeddings(self, t: torch.Tensor, zt: torch.Tensor, context) -> torch.Tensor:
		"""
		SIR-specific implementation to get Phi_t embeddings.
		Calls the GraphTransformer and reshapes the output.
		"""
		x, A, y, t0 = self.get_inputs(t, context)
		# Encoder (GraphTransformer) expected to output [B, d, S * feat]
		h_encoded = self.encoder(X=x, A=A, y=y, t=t0) 
		
		# Reshape to [B, d, S, feat] to represent Phi_t
		# feat is assumed to be hidden_dims['dx']
		feat_dim = self.aggregator.mlp[1].in_features # Get m from aggregator
		h = rearrange(h_encoded, 'b d (s f) -> b d s f', s=self.s, f=feat_dim)
		return h

import torch
import torch.nn as nn
import torch.nn.functional as F
from .nets.utae import UTAE, ConvBlock
from latentips.core.utils import tensor_slice

class MLPAggregator(nn.Module):
	"""
	rho: R^m -> R (scalar)
	"""
	def __init__(self, in_dim: int, h_dim: int = None, L: int = 2):
		super().__init__()
		m = in_dim
		h = in_dim if h_dim is None else h_dim
		layers = [nn.LayerNorm(m), nn.Linear(m, h), nn.ReLU()]
		for _ in range(L):
			layers += [nn.Linear(h, h), nn.ReLU()]
		layers.append(nn.Linear(h, 1))
		self.mlp = nn.Sequential(*layers)

	def forward(self, features: torch.Tensor) -> torch.Tensor:
		return self.mlp(features).squeeze(-1)

class InitialDistribution(nn.Module):
	def __init__(self, shape, init_logits: list = [1., -2., -7.]):
		super().__init__()
		self.shape = shape
		self.S = len(init_logits)
		self.logits = nn.Parameter(torch.tensor(init_logits).float(), requires_grad=False)

	def forward(self, context):
		B = context['obs_states'].size(0)
		return self.logits.unsqueeze(0).unsqueeze(0).unsqueeze(0).repeat(B, *self.shape, 1)  # (B,H,W,S)

class TwistNet(nn.Module):
	def __init__(self, S=3, d=256):
		super().__init__()
		self.S = S
		self.d = d

		self.backbone = UTAE(
			input_dim=4,
			encoder_widths=[64, 64, 64, 128],
			decoder_widths=[32, 32, 64, 128],
			out_conv=[32, S * d],
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=128,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		)

		self.init_net = UTAE(
			input_dim=4,
			encoder_widths=[32, 32, 64],
			decoder_widths=[32, 32, 64],
			out_conv=[32, S],
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=64,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		)
	

		self.aggregator = MLPAggregator(in_dim=d)

	def _get_phi_embeddings(self, t, z, context):
		B, H, W, S = z.shape
		# x: (B, K, C+1, H, W)  where last channel is current obs (binary)
		x = torch.cat([context['node_features'], context['obs_states'].unsqueeze(2)], dim=2)
		phi = self.backbone(t, x)                       # (B, S*d, H, W)
		return phi.permute(0, 2, 3, 1).reshape(B, H, W, S, -1)  # (B, H, W, S, d)

	@staticmethod
	def _select_current_embeddings(phi, z_onehot):
		# phi: (B,H,W,S,d); z_onehot: (B,H,W,S)
		return (phi * z_onehot.unsqueeze(-1)).sum(dim=3)  # (B,H,W,d)

	def _ensure_onehot(self, z):
		if z.dim() == 4 and z.size(-1) == self.S:
			return z.float()
		if z.dim() == 3:
			return F.one_hot(z.long(), num_classes=self.S).float()
		raise ValueError(f"z must be (B,H,W,S) or (B,H,W), got {tuple(z.shape)}")

	def forward(self, t, zt, context):
		# log h(t,z) = rho( sum_{i} Phi[i, z^i] )
		z_onehot = self._ensure_onehot(zt)
		phi = self._get_phi_embeddings(t, z_onehot, context)   # (B,H,W,S,d)
		sel = self._select_current_embeddings(phi, z_onehot)   # (B,H,W,d)
		S_sum = sel.sum(dim=(1, 2))                            # (B,d)
		return self.aggregator(S_sum)                          # (B,)

	def log_score_num(self, t, zt, context):
		# psi(z^{i->v}) for all pixels i and classes v
		z_onehot = self._ensure_onehot(zt)                      # (B,H,W,S)
		phi = self._get_phi_embeddings(t, z_onehot, context)   # (B,H,W,S,d)
		sel = self._select_current_embeddings(phi, z_onehot).unsqueeze(3)   # (B,H,W,1,d)
		base = sel.sum(dim=(1, 2), keepdim=True)             # (B,1,1,1,d)
		rho_arg = base + phi - sel                # (B,H,W,S,d)
		return self.aggregator(rho_arg)                        # (B,H,W,S)

	def log_score(self, t, zt, context):
		# advantage: psi(z^{i->v}) - psi(z)
		z_onehot = self._ensure_onehot(zt)
		psi_iv = self.log_score_num(t, z_onehot, context)      # (B,H,W,S)
		psi_z = (psi_iv * z_onehot).sum(dim=3, keepdim=True)   # (B,H,W,1)
		return psi_iv - psi_z                                  # (B,H,W,S)

	def get_unnorm_x_given_z0(self, context):
		B = context["obs_states"].size(0)
		t0 = torch.zeros(B, device=context["obs_states"].device)
		x = torch.cat([context["node_features"],
					   context["obs_states"].unsqueeze(2)], dim=2)
		# feat32 = self.backbone(t0, x, last_step=False)         # (B,32,H,W)
		# logits = self.init_head(feat32)                        # (B,S,H,W)
		logits = self.init_net(t0, x)						# (B,S,H,W)
		return logits.permute(0, 2, 3, 1)                      # (B,H,W,S)
	

class ScoreNet(nn.Module):
	def __init__(self, S=3):
		super().__init__()
		self.S = S

		self.score_net = UTAE(
			input_dim=4+S,
			encoder_widths=[64, 64, 64, 128],
			decoder_widths=[32, 32, 64, 128],
			out_conv=[32, S],
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=128,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		)

		self.twist_net = UTAE(
			input_dim=4+S,
			encoder_widths=[64, 64, 64, 128],
			decoder_widths=[32, 32, 64, 128],
			out_conv=[32, S],
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=128,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		)

		self.init_net = UTAE(
			input_dim=4,
			encoder_widths=[32, 32, 64],
			decoder_widths=[32, 32, 64],
			out_conv=[32, S],
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=64,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		)

	def _get_input(self, t, z_onehot, context):
		c = context['node_features']
		K = c.shape[1]
		# x: (B, K, C+1+S, H, W) 
		z_chw = z_onehot.permute(0, 3, 1, 2).unsqueeze(1).repeat(1,K,1,1,1)                 # (B,K,S,H,W)
		x = torch.cat([z_chw, c, context['obs_states'].unsqueeze(2)], dim=2)
		return x

	def _ensure_onehot(self, z):
		if z.dim() == 4 and z.size(-1) == self.S:
			return z.float()
		if z.dim() == 3:
			return F.one_hot(z.long(), num_classes=self.S).float()
		raise ValueError(f"z must be (B,H,W,S) or (B,H,W), got {tuple(z.shape)}")

	def forward(self, t, zt, context):
		# return log h(t,z)
		z_onehot = self._ensure_onehot(zt)
		x = self._get_input(t, z_onehot, context)
		log_twist = self.twist_net(t, x).mean(dim=(1,2,3))          # (B,)
		return log_twist 

	def log_score(self, t, zt, context):
		# advantage: psi(z^{i->v}) - psi(z)
		z_onehot = self._ensure_onehot(zt)
		x = self._get_input(t, z_onehot, context)
		score = self.score_net(t, x)                        # (B,S,H,W)
		return score.permute(0, 2, 3, 1)                      # (B,H,W,S)

	def get_unnorm_x_given_z0(self, context):
		B = context["obs_states"].size(0)
		t0 = torch.zeros(B, device=context["obs_states"].device)
		x = torch.cat([context["node_features"],
					   context["obs_states"].unsqueeze(2)], dim=2)
		logits = self.init_net(t0, x)						# (B,S,H,W)
		return logits.permute(0, 2, 3, 1)                      # (B,H,W,S)


class WFModel(nn.Module):
	"""
	Wildfire dynamics on 3 states per pixel:
	  0: unburned -> 1: burning -> 2: extinguished -> 0: unburned
	Returns per-pixel outgoing log-rates indexed at the current state, like SIRModel.
	Also provides a head for initial distribution logits from node_features at t=0.
	"""
	def __init__(self, S=3):
		super().__init__()
		self.S = S

		# Backbone that can output either features (last_step=False => 32 ch) or 3-ch maps (last_step=True)
		self.backbone = UTAE(
			input_dim=S,                     # per-time channels (assumed == S here)
			encoder_widths=[64, 64, 64, 128],
			decoder_widths=[32, 32, 64, 128],
			out_conv=[32, 3],               # 32-ch feats, then 3 logits: (0->1), (1->2), (2->0)
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=128,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		)

		# Initial distribution:
		self.init_net = UTAE(
			input_dim=3,
			encoder_widths=[32, 32, 64],
			decoder_widths=[32, 32, 64],
			out_conv=[32, S-1],
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=64,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		) 

	@staticmethod
	def _ensure_onehot(z, S):
		# z: (B,H,W,S) one-hot or (B,H,W) indices
		if z.dim() == 4 and z.size(-1) == S:
			return z.float()
		if z.dim() == 3:
			return F.one_hot(z.long(), num_classes=S).float()
		raise ValueError(f"z must be (B,H,W,S) or (B,H,W), got {tuple(z.shape)}")

	def forward(self, t, zt, context):
		"""
		Returns local outgoing log-rates at the current state:
		  idx_local_log_rates: (B,H,W,S),
		obtained by slicing the per-pixel (S×S) log-rate matrix with zt (one-hot).
		"""
		B, H, W, _ = zt.shape if zt.dim() == 4 else (None,)*4
		z_onehot = self._ensure_onehot(zt, self.S)           # (B,H,W,S)

		# node_features expected shape: (B, K, S, H, W)  (kept simple like Script 2)
		c = context['node_features']
		K = c.shape[1]

		# mask future covariates
		t_int = torch.floor(t).long()
		time_idx = torch.arange(K, device=c.device)[None, :]
		past_mask = time_idx <= t_int[:, None]
		c = c * past_mask[..., None,None,None]

		# Append current state as an extra channel at each timestep
		z_chw = z_onehot.permute(0, 3, 1, 2).unsqueeze(1).repeat(1,K,1,1,1)                 # (B,K,S,H,W)
		x = torch.cat([c, z_chw], dim=1)        # (B, K, C+S, H, W)

		# Predict the three allowed off-diagonal log-rates
		out = self.backbone(t, x)                            # (B, 3, H, W)
		log_r01 = out[:, 0]                                  # (B,H,W): 0 -> 1
		log_r12 = out[:, 1]                                  # (B,H,W): 1 -> 2
		log_r20 = out[:, 2]                                  # (B,H,W): 2 -> 1
		
		# Build full (S×S) log-rate matrix with -inf elsewhere (including diagonal)
		neg_inf = torch.tensor(float('-inf'), device=out.device, dtype=out.dtype)
		log_rates = neg_inf * torch.ones(
			(out.size(0), out.size(2), out.size(3), self.S, self.S),
			device=out.device, dtype=out.dtype
		)                                                    # (B,H,W,S,S)

		log_rates[..., 0, 1] = log_r01
		log_rates[..., 1, 2] = log_r12
		log_rates[..., 2, 1] = log_r20
		# diagonals remain -inf

		# Index at current state:
		idx_local_log_rates = tensor_slice(log_rates, z_onehot)  # (B,H,W,S)
		return idx_local_log_rates                            # (B,H,W,S)

	def get_unnorm_x_given_z0(self, context):
		"""
		Initial distribution head: logits over {0,1,2} per pixel from node_features only at t=0.
		Returns (B,H,W,S).
		"""
		B, K, *_ = context['node_features'].shape
		t0 = torch.zeros(B, device=context['node_features'].device)
		# if condition_on_first_obs:
		# 	first_obs = context['obs_states'][:, 0]               # (B,H,W)
		# 	first_obs = first_obs.unsqueeze(1).unsqueeze(1).repeat(1,K,1,1,1)  # (B,K,1,H,W)
		# 	x = torch.cat([context['node_features'], first_obs], dim=2)  # (B,K,C+1,H,W)
		# else:
		x = context['node_features']                           # (B,K,C,H,W)
		logits = self.init_net(t0, x)                        # (B,S-1,H,W)
		logits = logits.permute(0, 2, 3, 1)                      # (B,H,W,S-1)
		# Add - 1e2 to the last class (state 2: extinguished) to make it unlikely at t=0
		neg_inf = torch.ones_like(logits[..., :1]) * -1e2
		logits = torch.cat([logits, neg_inf], dim=-1)         # (B,H,W,S)
		return logits
	
class InitEncoder(nn.Module):
	"""
	Initial distribution encoder conditioning on first observation.
	"""
	def __init__(self, S=3):
		super().__init__()
		self.S = S

		self.init_net = UTAE(
			input_dim=4,
			encoder_widths=[32, 32, 64],
			decoder_widths=[32, 32, 64],
			out_conv=[32, S-1],
			str_conv_k=4,
			str_conv_s=2,
			str_conv_p=1,
			agg_mode="att_group",
			encoder_norm="group",
			n_head=4,
			d_model=64,
			d_k=4,
			return_maps=False,
			pad_value=0,
			padding_mode="reflect",
		)	

	def forward(self, context):
		B, K, *_ = context['node_features'].shape
		t0 = torch.zeros(B, device=context['node_features'].device)
		first_obs = context['obs_states'][:,0]                       # (B,H,W)
		first_obs = first_obs.unsqueeze(1).unsqueeze(1).repeat(1,K,1,1,1)  # (B,K,1,H,W)
		x = torch.cat([context['node_features'], first_obs], dim=2)  # (B,K,C+1,H,W)
		logits = self.init_net(t0, x)                        # (B,S-1,H,W)
		logits = logits.permute(0, 2, 3, 1)                      # (B,H,W,S-1)
		# Add - 1e2 to the last class (state 2: extinguished) to make it unlikely at t=0
		neg_inf = torch.ones_like(logits[..., :1]) * -1e2
		logits = torch.cat([logits, neg_inf], dim=-1)         # (B,H,W,S)
		return logits


class BernoulliDecoderFromNodeFeat(nn.Module):
	"""
	Binary observation model:
	  y=1 only possible if state is 'burning' (class 1). If state!=1 then y=0 w.p.1.
	  If state==1, y ~ Bernoulli(p(x)), where p depends ONLY on node_features.
	"""
	def __init__(self, in_ch: int, hidden: int = 32):
		super().__init__()
		# small conv head mapping node_features -> 1-channel logit
		self.head = nn.Sequential(
			nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
			nn.ReLU(),
			nn.Conv2d(hidden, 1, kernel_size=1),
		)

	def _p_from_context(self, context):
		# context['node_features']: (B,K,C,H,W)
		feats = context['node_features']
		B, K, C, H, W = feats.shape
		# simple temporal pooling (mean over K)
		x = feats.mean(dim=1)               # (B,C,H,W)
		logit = self.head(x).squeeze(1)     # (B,H,W)
		return torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)  # (B,H,W)

	def sample(self, z, context):
		# z: (B,H,W,S) one-hot
		p = self._p_from_context(context)            # (B,H,W)
		burning = z[..., 1].bool()                   # (B,H,W)
		y = torch.zeros_like(p)
		y[burning] = torch.bernoulli(p[burning])
		return y

	def log_p_x_given_zt(self, y, z, context):
		"""
		y: (B,H,W) ∈ {0,1}; z: (B,H,W,S) one-hot
		returns per-batch log-likelihood summed over H,W: (B,)
		"""
		eps = 1e-12
		y = y.float()
		p = self._p_from_context(context)            # (B,H,W)
		burning = z[..., 1].bool()                   # (B,H,W)

		# log-likelihood
		ll = torch.zeros_like(p)
		# burning pixels: Bernoulli(p)
		if burning.any():
			pb = p[burning].clamp(eps, 1 - eps)
			yb = y[burning]
			ll_b = yb * torch.log(pb) + (1 - yb) * torch.log(1 - pb)
			ll[burning] = ll_b
		# non-burning: must be y=0; y=1 => impossible
		non_burning = ~burning
		if non_burning.any():
			yn = y[non_burning]
			ll_n = torch.where(yn > 0.5, torch.full_like(yn, -1e9), torch.zeros_like(yn))
			ll[non_burning] = ll_n

		return ll.flatten(1).sum(dim=1)  # (B,)


class BernoulliDecoderConstantP(nn.Module):
	"""
	Bernoulli obs with state-dependent noise:
	  burning:      P(x=1) = p_on
	  not burning:  P(x=1) = p_off
	"""
	def __init__(self, init_on: float = 0.95, init_off: float = 0.001, learn_off: bool = False):
		super().__init__()
		self.burning_idx = 1
		self.logit_on  = nn.Parameter(torch.logit(torch.tensor(init_on)))
		# you can freeze p_off by setting learn_off=False
		self.logit_off = nn.Parameter(torch.logit(torch.tensor(init_off)), requires_grad=learn_off)

	def _probs(self, zt):
		# zt: (B, *site_shape, S) one-hot
		burn = zt[..., self.burning_idx]                # (B, *site_shape)
		p_on  = torch.sigmoid(self.logit_on)
		p_off = torch.sigmoid(self.logit_off)
		# Mix by state; clamp to avoid log(0)
		p = (p_off + (p_on - p_off) * burn).clamp(1e-6, 1 - 1e-6)
		return p

	def sample(self, zt):
		p = self._probs(zt)
		return torch.bernoulli(p)                       # (B, *site_shape)

	def log_p_x_given_zt(self, x, zt):
		# x: (B, *site_shape) in {0,1}, zt: (B, *site_shape, S) one-hot
		x = x.float()
		p = self._probs(zt)
		ll = x * torch.log(p) + (1 - x) * torch.log(1 - p)
		return ll.view(ll.size(0), -1).sum(-1)         # (B,)

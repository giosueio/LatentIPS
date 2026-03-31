import torch
import torch.nn.functional as F
from einops import rearrange

def compute_avg_ess(log_w: torch.Tensor, M: int) -> torch.Tensor:
	"""Average effective sample size over the batch."""
	bM = log_w.shape[0]
	b = int(bM / M)
	log_w = log_w.reshape(b, M)
	weights = F.softmax(log_w, dim=1)
	ess = 1.0 / (weights**2).sum(dim=1)
	return ess.mean()

def rescale_time(t: torch.Tensor, t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
	"""Rescale time to [t0, t1] interval"""
	return t0 + (t1 - t0) * t

def reshape_as(x: torch.Tensor, shape: torch.Size) -> torch.Tensor:
	"""Reshape tensor to match give shape"""
	while len(x.shape) < len(shape):
		x = x.unsqueeze(-1)
	return x.expand(shape)

def sample_zt(probs = None, logits = None):
	"""Sample latent state from distribution"""
	original_shape = probs.shape if probs is not None else logits.shape
	if probs is not None:
		zt = torch.distributions.Categorical(probs=probs).sample()
	elif logits is not None:
		zt = torch.distributions.Categorical(logits=logits).sample()
	zt = torch.nn.functional.one_hot(zt, num_classes=original_shape[-1]).float()
	return zt.reshape(original_shape)

def tensor_slice(data, one_hot):
	'''
	data: [b, *, s, s], [b, *, s, s-1] or [b, *, s]
	one_hot: [b, *, s]
	returns: [b, *, s-1] or [b, *]
	'''
	if data.shape != one_hot.shape and data.shape[-1] == (one_hot.shape[-1] - 1):
		# Case: data is [b, *, s, s-1]
		expanded_one_hot = one_hot.unsqueeze(-1).expand(*one_hot.shape, data.shape[-1])
		result = data[expanded_one_hot.bool()]
		try:
			return result.view(*data.shape[:-2], data.shape[-1])
		except:
			# count nans in every variable
			print("There are nans in the data")
		return result.view(*data.shape[:-2], data.shape[-1])
	elif data.shape != one_hot.shape and data.shape[-1] == one_hot.shape[-1]:
		# Case: data is [b, *, s, s]
		expanded_one_hot = one_hot.unsqueeze(-1).expand_as(data)
		result = data[expanded_one_hot.bool()]
		try:
			return result.view(*data.shape[:-1])
		except:
			print("There are nans in the data")
		return result.view(*data.shape[:-1])
	else:
		# Case: data is [b, *, s]
		return (data * one_hot).sum(dim=-1)

def get_segment(samples_path, time_path, log_weights, context, s, s_type, dt, lag_len):
	# 'latent' (s = t) or 'observation' (s = k, we index t_k)
	step_size = int(1/dt)
	if s_type == 'observation':
		t_idx = (s+1) * step_size - 1 # s is obs. time idx, going from 0 to K-1
		k = s
	elif s_type == 'latent':
		t_idx = s
		k = s // step_size # s is latent time idx, going from 0 to K*step_size-1
		
	b, M, *_ = samples_path.shape
	device = samples_path.device

	batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, M)
	particle_idx = torch.arange(M, device=device).unsqueeze(0).expand(b, M)
	t_idx = t_idx.unsqueeze(1).expand(b, M)

	t = time_path[batch_idx, particle_idx, t_idx]
	zt = samples_path[batch_idx, particle_idx, t_idx]
	log_wt = log_weights[batch_idx, particle_idx, t_idx]
	
	t = rearrange(t, 'b m ... -> (b m) ...', b=b)
	zt = rearrange(zt, 'b m ... -> (b m) ...', b=b)

	k = k.repeat_interleave(M, dim=0) 
	context_segment = get_context_segment(lag_len, context, k)
	return t, zt, log_wt, context_segment


def get_context_segment(lag_len, context, k):
	"""
	Get context for a single segment
	Specify a value of k to get the context for the segment (t_k, t_{k+1}], where 0 = t_0 < t_1 < ... < t_K < t_{max} 
	"""
	device = context['obs_states'].device
	batch_idx = torch.arange(context['obs_states'].shape[0], device=device)
	
	if isinstance(k, int):
		k = torch.full((batch_idx.shape[0],), k, device=device)
	return {
			't_prev': torch.where(k > 0, context['obs_times'][batch_idx, k - 1], 
								torch.zeros_like(context['obs_times'][:, 0])),
			'x_next': context['obs_states'][batch_idx.unsqueeze(1), 
										k.unsqueeze(1) + torch.arange(lag_len, device=device)],
			't_next': context['obs_times'][batch_idx.unsqueeze(1), 
										k.unsqueeze(1) + torch.arange(lag_len, device=device)],
			'adj_matrix': context['adj_matrix'],
			'node_features': context['node_features'],
			'mask': context['mask'],
		}

def pad_batch(future_mask_value, lag_len, t_max, context):
	"""Pad x_next and t_next to ensure each segment has a context dict of the same shape"""
	b, K, *n = context['obs_states'].shape
	context['obs_states'] = torch.cat([context['obs_states'], future_mask_value * torch.ones(b, lag_len, *n, device=context['obs_states'].device)], dim=1)
	context['obs_times'] = torch.cat([context['obs_times'], t_max * torch.ones(b, lag_len, device=context['obs_times'].device)], dim=1)
	return context

def repeat_M_times(context, M):
	"""Repeat context M times"""
	context_copy = context.copy()
	for key in context_copy:
		if key != 'mask':
			context_copy[key] = context_copy[key].repeat_interleave(M, dim=0)
	return context_copy

def get_mask(zt: torch.Tensor, custom_mask) -> torch.Tensor | None:
    """Broadcast a user mask or call a mask factory. Returns None if no mask."""
    if torch.is_tensor(custom_mask):
        return custom_mask.float().expand(zt.shape[:-1] + (zt.shape[-1], zt.shape[-1]))
    if callable(custom_mask):
        return custom_mask(zt)
    return None

## SMC stuff

def resample(zt, log_w, M, twist=None):
	"""
	Resample particles using Systematic Resampling.

	Args:
		zt: Particle states, shape (bM, *n).
		log_w: Log weights of particles, shape (bM,).
		M: Number of particles per batch element.
		twist: Optional twist values associated with particles, shape (bM,).

	Returns:
		A tuple containing:
		- Resampled particle states, shape (bM, *n).
		- Resampled twist values (or None), shape (bM,).
		- Ancestor indices, shape (bM,).
	"""
	bM, *n_dims = zt.shape
	b = bM // M
	device = zt.device

	# Reshape inputs to (b, M, ...)
	zt = zt.reshape(b, M, *n_dims)
	log_w = log_w.reshape(b, M)
	if twist is not None:
		twist = twist.reshape(b, M)

	# Calculate normalized weights
	weights = F.softmax(log_w, dim=1)  # Shape: (b, M)

	# --- Systematic Resampling Logic ---
	# Calculate cumulative sum of weights (CDF)
	cdf = torch.cumsum(weights, dim=1) # Shape: (b, M)

	# Generate starting point for pointers
	# Ensure u0 is correctly broadcastable for addition with arange
	u0 = torch.rand(b, 1, device=device) / M # Shape: (b, 1)

	# Generate sampling pointers
	pointers = u0 + torch.arange(0, 1, 1/M, device=device).unsqueeze(0) # Shape: (1, M) -> broadcast to (b, M)

	# Find ancestor indices using searchsorted
	# We look for the first index j such that cdf[j] >= pointers[i]
	# `searchsorted` finds insertion points; `right=True` gives indices `i` where `cdf[i-1] <= pointers < cdf[i]`
	# This corresponds to finding the upper bound, which is what we want.
	indices = torch.searchsorted(cdf, pointers, right=True) # Shape: (b, M)

	# Clamp indices to be within [0, M-1] just in case of numerical issues at the boundaries
	indices.clamp_(0, M - 1)
	# --- End Systematic Resampling Logic ---

	# Sample the particles using advanced indexing
	batch_indices = torch.arange(b, device=device).unsqueeze(1).expand(b, M) # Shape: (b, M)
	zt_resampled = zt[batch_indices, indices] # Shape: (b, M, *n_dims)

	twist_resampled = None
	if twist is not None:
		twist_resampled = twist[batch_indices, indices] # Shape: (b, M)
		twist_resampled = twist_resampled.reshape(bM,) # Reshape back

	# Reshape results back to (bM, ...)
	zt_resampled = zt_resampled.reshape(bM, *n_dims)
	indices_flat = indices.reshape(bM,) # Reshape indices for output consistency

	return zt_resampled, twist_resampled, indices_flat

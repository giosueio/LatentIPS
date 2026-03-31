import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import (
	rescale_time,
	reshape_as,
	sample_zt, 
	get_mask,
	tensor_slice,
	repeat_M_times,
	resample,
	compute_avg_ess,
)
from einops import rearrange

class LatentIPS(nn.Module):
	def __init__(
		self,
		s,
		log_out_rates_model,
		initial_dist,
		twist_model,
		emission_model,
		t_max=1,
		full_context=False,
		lag_len=5,
		future_mask_value=-3.,
		init_encoder=None,
	):
		super().__init__()
		self.s = s
		self.log_out_rates_model = log_out_rates_model
		self.initial_dist = initial_dist
		self.twist_model = twist_model
		self.emission_model = emission_model
		self.init_encoder = init_encoder
		self.t_max = t_max

		self.full_context = full_context
		self.lag_len = lag_len
		self.future_mask_value = future_mask_value

	def sample_trajectory(
		self,
		context,
		dt=0.01,
		q_type="prior",
		pad=True,
		smc=False,
		twisted=True,
		M=1,
		ess_min_percent=1.0,
		alpha=1.0,
		return_sample=False,
		lagged=False,
	):
		"""Sample full trajectory from LatentIPS (CRN-aware)."""
		if pad and not self.full_context:
			context = self.pad_batch(context)
		context = repeat_M_times(context, M)		

		x_seq = context['obs_states']
		bM, K, *site_shape = x_seq.shape
		b = int(bM / M)
		K = K - self.lag_len
		device = x_seq.device

		eps = 1e-12
		c0 = self.get_context_segment(context, 0)
		skip_first_zero_seg = (c0['t_next'][:, 0] - c0['t_prev']).abs().max() <= eps
		n_per_seg = int(1.0 / dt)  # matches your time_steps_in_loop
		# total time rows: initial row + microsteps for segments we actually simulate
		Tlen = 1 + ((K + 1) - (1 if skip_first_zero_seg else 0)) * n_per_seg

		samples_path = torch.zeros((Tlen, bM, *site_shape, self.s), device=device)
		time_path = torch.zeros((Tlen, bM), device=device)
		log_weights = torch.zeros((Tlen, bM), device=device)
		ancestry = torch.zeros((Tlen, bM), device=device, dtype=torch.long)
		ess = torch.zeros((Tlen,), device=device)

		idx = 0
		time_path[idx] = torch.zeros((bM,), device=device)
		zt, log_twist, log_w, avg_ess = self.sample_initial(
			context=context, q_type=q_type, smc=smc, twisted=twisted, 
			M=M, alpha=alpha, lagged=lagged
		)
		samples_path[idx] = zt
		log_weights[idx] = log_w
		ess[idx] = avg_ess

		identity_ancestor_map = torch.arange(M, device=device, dtype=torch.long).repeat(b)
		ancestry[idx] = identity_ancestor_map

		batch_idx = torch.arange(b, device=device).unsqueeze(1)
		time_steps_in_loop = torch.arange(0, 1, dt, device=device)
		with torch.no_grad():
			for k in range(K + 1):
				if skip_first_zero_seg and k == 0:
					continue
				context_k = self.get_context_segment(context, k)
				t_prev = context_k['t_prev']
				t_next = context_k['t_next'][:, 0] if context_k['t_next'] is not None else torch.ones(bM, device=device) * self.t_max

				for i, t in enumerate(time_steps_in_loop):
					if smc and avg_ess < (ess_min_percent * M) and (k < K):
						z_hat, prev_log_twist, ancestors = resample(zt, log_w, M, log_twist)
						ancestry[idx] = ancestors
						log_w = torch.zeros((bM,), device=device)
						log_weights[idx - 1] = torch.zeros((bM,), device=device)
						if return_sample:
							history_slice = slice(0, idx + 1)
							ancestors_reshaped = rearrange(ancestors, '(b m) -> b m', b=b)
							path_history = rearrange(samples_path[history_slice], 't (b m) ... -> t b m ...', b=b, m=M)
							resampled_history = path_history[:, batch_idx, ancestors_reshaped]
							samples_path[history_slice] = rearrange(resampled_history, 't b m ... -> t (b m) ...')
					else:
						z_hat = zt
						prev_log_twist = log_twist
						ancestry[idx] = identity_ancestor_map

					idx = idx + 1
					t_scaled = rescale_time(t, t_prev, t_next)
					dt_scaled = dt * (t_next - t_prev)
					log_out_rates = self.log_out_rates_model(t=t_scaled, zt=z_hat, context=context_k)
					prior_trans_prob = self.get_transition_probs(
						z_hat, log_out_rates=log_out_rates, dt=dt_scaled, context=context_k
					)
					if (k == K) or (q_type in ["prior", "prior_encode_first"]):
						q_trans_prob = prior_trans_prob
					else:
						if q_type == "delta_optimal":
							twist_all = (self.twist_model.log_score_num(t=t_scaled + dt_scaled, zt=z_hat, context=context_k) / alpha).exp()
							q_trans_prob = self.get_transition_probs(z_hat, log_out_rates=log_out_rates, dt=dt_scaled, context=context_k) * twist_all + 1e-12
							q_trans_prob = q_trans_prob / q_trans_prob.sum(dim=-1, keepdim=True)
						elif q_type == "inf_optimal":
							log_score = self.twist_model.log_score(t=t_scaled, zt=z_hat, context=context_k) / alpha
							if lagged:
								log_out_rates = self.log_out_rates_model_lagged(t=t_scaled, zt=z_hat, context=context_k)
							q_trans_prob = self.get_transition_probs(
								z_hat, log_out_rates=log_out_rates, dt=dt_scaled, 
								log_score=log_score, context=context_k
							)

					zt = sample_zt(q_trans_prob)
					samples_path[idx] = zt
					time_path[idx] = t_scaled + dt_scaled

					log_p_trans_prob = (zt * prior_trans_prob + 1e-12).log().sum(dim=tuple(range(1, zt.dim())))
					log_q_trans_prob = (zt * q_trans_prob  + 1e-12).log().sum(dim=tuple(range(1, zt.dim())))
					log_v = log_p_trans_prob - log_q_trans_prob

					is_last_step = i == (len(time_steps_in_loop) - 1)
					if is_last_step:
						x_next = context_k['x_next'][:, 0]
						log_v = log_v + self.emission_model.log_p_x_given_zt(x_next, zt)

					if smc and twisted and (k < K):
						if is_last_step:
							context_next = self.get_context_segment(context, k + 1)
							log_twist = self.twist_model(t_scaled + dt_scaled, zt, context=context_next)
						else:
							log_twist = self.twist_model(t_scaled + dt_scaled, zt, context=context_k)
						log_v = log_v + (log_twist - prev_log_twist) / alpha

					log_w = log_w + log_v
					log_weights[idx] = log_w
					avg_ess = compute_avg_ess(log_w, M)
					ess[idx] = avg_ess

		out = (samples_path, time_path, log_weights, ess)
		if smc:
			return out + (ancestry,)
		else:
			return out

	def sample_initial(self, context, q_type, smc, twisted, M, alpha, lagged):
		context0 = self.get_context_segment(context, 0)
		device = context0['t_prev'].device
		logit_p0 = self.initial_dist(context0)
		if q_type == "inf_optimal":
			logit_guide = self.twist_model.get_unnorm_x_given_z0(context0)
			if lagged:
				logit_p0_lagged = self.initial_dist_lagged(context0)
				logit_q0 = logit_guide + logit_p0_lagged
			else:
				logit_q0 = logit_guide + logit_p0
			z_init = sample_zt(logits=logit_q0)
			log_w = (logit_p0 * z_init - logit_q0 * z_init).sum(dim=tuple(range(1, z_init.dim())))
		elif q_type == "prior_encode_first":
			if self.init_encoder is None:
				raise ValueError("init_encoder must be provided for q_type 'prior_encode_first'")
			logit_p0_enc = self.init_encoder(context0)
			z_init = sample_zt(logits=logit_p0_enc)
			log_w = (logit_p0 * z_init - logit_p0_enc * z_init).sum(dim=tuple(range(1, z_init.dim())))
		elif q_type == "prior":
			z_init = sample_zt(logits=logit_p0)
			log_w = torch.zeros((z_init.shape[0],), device=device)

		if torch.all(context0['t_next'][:,0] == torch.zeros_like(context0['t_next'][:,0])):
			# if first obs time is 0, weight by emission prob
			x_next = context0['x_next'][:, 0]
			log_w = log_w + self.emission_model.log_p_x_given_zt(x_next, z_init)

		t0 = torch.zeros(z_init.shape[0], device=device)
		log_twist = None
		if smc and twisted:
			log_twist = self.twist_model(t0, z_init, context0)
			log_w = log_w + log_twist / alpha
		avg_ess = compute_avg_ess(log_w, M)
		return z_init, log_twist, log_w, avg_ess

	def log_rnd_p_q(self, zt, z_next, log_out_rates, log_score, dt, context):
		log_p_rates = self.get_log_out_rates(
			log_out_rates=log_out_rates, zt=zt, context=context, dt=dt
		)
		off_diag_p_rates = F.relu(log_p_rates.exp())
		jump = F.relu(z_next - zt)
		dt = reshape_as(dt, off_diag_p_rates.shape)
		log_rnd = dt * off_diag_p_rates * (log_score - 1) - jump * log_score
		return log_rnd.sum(dim=tuple(range(1, zt.dim())))

	def sample_obs_states_and_times(self, K, samples_path, time_path, context):
		Tlen, bM = time_path.shape
		device = time_path.device

		first_is_zero = context['obs_times'][:, 0].abs().max() <= 1e-12
		last_is_tmax = (context['obs_times'][:, K-1] - self.t_max).abs().max() <= 1e-12
		
		if first_is_zero and last_is_tmax:
			stride = Tlen // (K - 1)
			time_idx = (torch.arange(0, K, device=device) * stride).unsqueeze(1).expand(-1, bM)
		else:
			stride = Tlen // (K + 1)
			time_idx = (torch.arange(1, K + 1, device=device) * stride).unsqueeze(1).expand(-1, bM)
		
		batch_idx = torch.arange(bM, device=device)

		obs_times = time_path[time_idx, batch_idx]          # (K, bM)
		z_states  = samples_path[time_idx, batch_idx]       # (K, bM, H, W, S)

		Kb = K * bM
		site_shape = z_states.shape[2:-1]                   # (H, W)
		z_flat = z_states.reshape(Kb, *site_shape, self.s)  # (K*bM, H, W, S)

		y_flat = self.emission_model.sample(z_flat)         # (K*bM, H, W)
		obs_states = y_flat.view(K, bM, *site_shape)        # (K, bM, H, W)

		return rearrange(obs_states, 'k b ... -> b k ...'), rearrange(obs_times, 'k b -> b k')


	def get_out_rates(self, log_out_rates, zt=None, context=None, log_score=None, bound=False, dt=None):
		mask = get_mask(zt, context['mask']) if 'mask' in context else None
		if log_score is not None:
			log_out_rates = log_out_rates + log_score
		if bound:
			if dt is None:
				raise ValueError('dt must be provided for bound computation')
			s = zt.shape[-1]
			u_bound = reshape_as(1/((s-1)*dt), log_out_rates.shape).log()
			log_out_rates = torch.min(log_out_rates, u_bound)
		rates = log_out_rates.exp()
		if mask is not None:
			mask = tensor_slice(mask, zt)
			rates = rates * mask
		rates[zt.bool()] = - torch.sum(rates, dim=-1).flatten()
		return rates

	def get_log_out_rates(self, log_out_rates, zt=None, context=None, log_score=None, bound=False, dt=None):
		mask = get_mask(zt, context['mask']) if 'mask' in context else None
		if log_score is not None:
			log_out_rates = log_out_rates + log_score
		if bound:
			if dt is None:
				raise ValueError('dt must be provided for bound computation')
			s = zt.shape[-1]
			u_bound = reshape_as(1/((s-1)*dt), log_out_rates.shape).log()
			log_out_rates = torch.min(log_out_rates, u_bound)
		if mask is not None:
			mask = tensor_slice(mask, zt)
			log_out_rates = log_out_rates.masked_fill(mask == 0, float('-inf'))
		return log_out_rates

	def get_transition_probs(self, zt, log_out_rates, dt, log_score=None, context=None):
		rates = self.get_out_rates(
			log_out_rates=log_out_rates, zt=zt, context=context,
			log_score=log_score, bound=True, dt=dt
		)
		return zt + rates * reshape_as(dt, rates.shape)

	def get_context_segment(self, context, k):
		device = context['obs_states'].device
		batch_idx = torch.arange(context['obs_states'].shape[0], device=device)
		if isinstance(k, int):
			k = torch.full((batch_idx.shape[0],), k, device=device)
		out_dict = {
				't_prev': torch.where(k > 0, context['obs_times'][batch_idx, k - 1],
									torch.zeros_like(context['obs_times'][:, 0])),
				'x_next': context['obs_states'][batch_idx.unsqueeze(1),
												k.unsqueeze(1) + torch.arange(self.lag_len, device=device)],
				't_next': context['obs_times'][batch_idx.unsqueeze(1),
												k.unsqueeze(1) + torch.arange(self.lag_len, device=device)],
				'node_features': context['node_features'],
			}
		if 'adj_matrix' in context:
			out_dict['adj_matrix'] = context['adj_matrix']
		if 'mask' in context:
			out_dict['mask'] = context['mask']
		if self.full_context:
			out_dict['obs_states'] = context['obs_states']
		if 'sir_params' in context:
			out_dict['sir_params'] = context['sir_params']
		return out_dict

	def pad_batch(self, context):
		b, K, *n = context['obs_states'].shape
		context['obs_states'] = torch.cat(
			[context['obs_states'],
			 self.future_mask_value * torch.ones(b, self.lag_len, *n, device=context['obs_states'].device)],
			dim=1
		)
		context['obs_times'] = torch.cat(
			[context['obs_times'],
			 self.t_max * torch.ones(b, self.lag_len, device=context['obs_times'].device)],
			dim=1
		)
		return context
	

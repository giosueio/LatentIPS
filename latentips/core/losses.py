import torch
import torch.nn.functional as F
from einops import rearrange
from .utils import reshape_as
import numpy as np
import matplotlib.pyplot as plt

### CTMC transition log density

def log_p_zt_given_zs(zs, zt, log_rates, dt):
	'''
	log p(z_t | z_s) \approx - (t - s) \sum_{i \in I} \sum_{z^i \neq z_s^i} r_s^i(z^i | z_s) + \sum_{i \in I} log r_s^i(z^i_t | z_s)^{ 1(z^i_t \neq z_s^i) }
	'''
	jump = F.relu(zt - zs)
	# set diagonal to zero
	rates = log_rates.exp()
	rates = rates.masked_fill(zs.bool(), 0.)

	dt = reshape_as(dt, rates.shape)
	wait_part = dt * rates

	jump_part = log_rates.masked_fill(~jump.bool(), 0.)
	if jump_part[0].sum() < -1e9:
		print(f'z current: {zs[0]}, z next: {zt[0]}, log_rates: {log_rates[0]}, dt: {dt[0]}')
		print(f'jump_part: {jump_part[0]}, wait_part: {wait_part[0]}')
		raise ValueError('- inf in log rates, impossible transition')
	
	log_p_zt_given_zs = jump_part - wait_part
	return log_p_zt_given_zs.sum(dim=tuple(range(1, log_p_zt_given_zs.dim())))

### Twist Losses

def q0_loss(hipm, z0, context0, log_w0=None):
	with torch.no_grad():
		logit_p0 = hipm.initial_dist(context0)
	logit_q0 = hipm.twist_model.get_unnorm_x_given_z0(context0) + logit_p0
	if logit_q0.dim() == 3:
		logit_q0 = rearrange(logit_q0, 'b d s -> b s d')
	elif logit_q0.dim() == 4:
		logit_q0 = rearrange(logit_q0, 'b h w s -> b s h w')
	
	loss_q0 = F.cross_entropy(logit_q0, target=z0.argmax(dim=-1), reduction='none').sum(dim=tuple(range(1, logit_q0.dim()-1)))
	if log_w0 is not None:
		b, M = log_w0.shape
		loss_q0 = rearrange(loss_q0, '(b m) ... -> b m ...', m=M)
		loss_q0 = (F.softmax(log_w0, dim=1) * loss_q0).sum(dim=1).mean()
	else:
		loss_q0 = loss_q0.mean()
	return loss_q0

def q0_encoder_loss(hipm, z0, context0):
	logit_q0 = hipm.init_encoder(context0)
	if logit_q0.dim() == 3:
		logit_q0 = rearrange(logit_q0, 'b d s -> b s d')
	elif logit_q0.dim() == 4:
		logit_q0 = rearrange(logit_q0, 'b h w s -> b s h w')
	
	loss_q0 = F.cross_entropy(logit_q0, target=z0.argmax(dim=-1), reduction='none').sum(dim=tuple(range(1, logit_q0.dim()-1)))
	loss_q0 = loss_q0.mean()
	return loss_q0


def dre_loss(hipm, t, zt_pos, context, zt_neg, log_wt=None):
	# t, zt_pos, zt_neg should have shape (b*M, ...)
	# log_wt should have shape (b, M) or None
	# Density ratio estimation loss
	log_twist_pos = hipm.twist_model(t, zt_pos, context)
	log_twist_neg = hipm.twist_model(t, zt_neg, context)
		
	twist_loss = F.binary_cross_entropy_with_logits(log_twist_pos, target=torch.ones_like(log_twist_pos), reduction='none') + \
		F.binary_cross_entropy_with_logits(log_twist_neg, target=torch.zeros_like(log_twist_neg), reduction='none')

	if log_wt is not None:
		b, M = log_wt.shape
		twist_loss = rearrange(twist_loss, '(b m) ... -> b m ...', m=M)
		twist_loss = (F.softmax(log_wt, dim=1) * twist_loss).sum(dim=1).mean()
	else:
		twist_loss = twist_loss.mean()
	acc = ((log_twist_pos > 0).float().mean() + (log_twist_neg < 0).float().mean()) / 2

	return twist_loss, acc

def rev_kl_loss(hipm, s, zs, t, zt, context, log_wt=None, alpha=1.0):
	"""
	Reverse-KL:  E_p[ -log q(z_t | z_s) ].
	"""
	log_out_rates = hipm.log_out_rates_model(s, zs, context).detach()
	log_score = hipm.twist_model.log_score(s, zs, context)

	log_q_rates = hipm.get_log_out_rates(log_out_rates=log_out_rates, log_score=log_score, zt=zt, context=context)
	dt = (t - s)

	q_nll = - 1/dt * log_p_zt_given_zs(zs, zt, log_q_rates, dt)
	if log_wt is not None:
		b, M = log_wt.shape
		q_nll = rearrange(q_nll, '(b m) -> b m', m=M)
		q_nll = (F.softmax(log_wt, dim=1) * q_nll).sum(dim=1).mean()
	else:
		q_nll = q_nll.mean()
	return q_nll, None




### Model Losses
	
def ecdll_init(hipm, context0, log_w0):
	""" Compute E_{q(z_0 | x_{1:K})} [ log p(z_0) ] """
	logit_p0 = hipm.initial_dist(context0)
	with torch.no_grad():
		logit_q0 = hipm.twist_model.get_unnorm_x_given_z0(context0) + hipm.initial_dist(context0)
	e_z0_ll = (F.softmax(logit_q0, dim=-1) * F.log_softmax(logit_p0, dim=-1)).sum(dim=tuple(range(1, logit_q0.dim())))  
	e_z0_ll = rearrange(e_z0_ll, '(b m) -> b m', b=log_w0.shape[0])  # (b, M)
	return (F.softmax(log_w0, dim=1) * e_z0_ll).sum(dim=1)  # (b, M) -> (b,)

def ecdll_init_no_w(hipm, context0):
	""" Compute E_{q(z_0 | x_{1:K})} [ log p(z_0) ] """
	logit_p0 = hipm.initial_dist(context0)
	with torch.no_grad():
		logit_q0 = hipm.twist_model.get_unnorm_x_given_z0(context0) + hipm.initial_dist(context0)
	e_z0_ll = (F.softmax(logit_q0, dim=-1) * F.log_softmax(logit_p0, dim=-1)).sum(dim=tuple(range(1, logit_q0.dim())))  
	e_z0_ll = rearrange(e_z0_ll, '(b m) -> b m', b=context0['obs_times'].shape[0])  # (b, M)
	return e_z0_ll.mean(dim=1)  # (b, M) -> (b,)

def ecdll_latent(hipm, t, zt, t_next, zt_next,context_segment, log_wt):
	""" Compute E_{q(z_[0, t_max] | x_{1:K})} [ log p(z_[0, t_max]) ] """
	b, M = log_wt.shape
	
	log_p_rates = hipm.log_out_rates_model(t, zt, context_segment)
	log_p_rates = hipm.get_log_out_rates(log_out_rates=log_p_rates, zt=zt, context=context_segment)

	dt = t_next - t
	e_z_ll_unweighted = rearrange(log_p_zt_given_zs(zt, zt_next, log_p_rates, dt), '(b m) -> b m', b=b)  # (b, M)
	return (F.softmax(log_wt, dim=1) * e_z_ll_unweighted).sum(dim=1) # (b, M) -> (b,)

def ecdll_latent_no_w(hipm, t, zt, t_next, zt_next, context_segment):
	""" Compute E_{q(z_[0, t_max] | x_{1:K})} [ log p(z_[0, t_max]) ] """
	log_p_rates = hipm.log_out_rates_model(t, zt, context_segment)
	log_p_rates = hipm.get_log_out_rates(log_out_rates=log_p_rates, zt=zt, context=context_segment)

	dt = t_next - t
	return (1/dt * log_p_zt_given_zs(zt, zt_next, log_p_rates, dt)).mean()

def ecdll_obs(hipm, zt, context_segment, log_wt):
	"""Compute E_{q(z_{t_k} | x_{1:K})} [ log p(x_{t_k} | z_{t_k}) ]"""
	b, M = log_wt.shape
	x_next = context_segment['x_next'][:,0]
	log_p_x_given_zt_unweighted = rearrange(hipm.emission_model.log_p_x_given_zt(x_next, zt), '(b m) -> b m', b=b) # (b, M)
	return (F.softmax(log_wt, dim=1) * log_p_x_given_zt_unweighted).sum(dim=1) # (b, M) -> (b,)

def ecdll_obs_now(hipm, zt, context_segment):
	"""Compute E_{q(z_{t_k} | x_{1:K})} [ log p(x_{t_k} | z_{t_k}) ]"""
	x_next = context_segment['x_next'][:,0]
	log_p_x_given_zt = hipm.emission_model.log_p_x_given_zt(x_next, zt)
	return log_p_x_given_zt.mean() # (b,) -> (1,)

def ecdll_latent_full(hipm, samples_path, time_path, log_weights, context):
	b, M, t_steps, *_ = samples_path.shape
	device = samples_path.device
	path_ecdll = 0
	log_wT = log_weights[:, :, -1]  # (b, M)

	K = context['obs_times'].shape[1] - hipm.lag_len # we need to account for padding
	step_size = int((t_steps-1)/(K+1)) # this is 1 / dt

	batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, M)
	particle_idx = torch.arange(M, device=device).unsqueeze(0).expand(b, M)
	for i in range(t_steps - 1):
		t_idx = torch.tensor([i], device=device).unsqueeze(1).expand(b, M)
		t = time_path[batch_idx, particle_idx, t_idx]
		zt = samples_path[batch_idx, particle_idx, t_idx]
		t_next = time_path[batch_idx, particle_idx, t_idx + 1]
		zt_next = samples_path[batch_idx, particle_idx, t_idx + 1]

		t = rearrange(t, 'b m ... -> (b m) ...', b=b)
		zt = rearrange(zt, 'b m ... -> (b m) ...', b=b)
		t_next = rearrange(t_next, 'b m ... -> (b m) ...', b=b)
		zt_next = rearrange(zt_next, 'b m ... -> (b m) ...', b=b)
	
		k = torch.tensor([i // step_size], device=device).repeat_interleave(b*M, dim=0)
		context_segment = hipm.get_context_segment(context, k)
		path_ecdll = path_ecdll + log_p_zt_given_zs(
			zt, zt_next,
			log_rates = hipm.get_log_out_rates(
				log_out_rates=hipm.log_out_rates_model(t, zt, context_segment), 
				zt=zt, 
				context=context_segment
			),
			dt = t_next - t
		)
	path_ecdll = rearrange(path_ecdll, '(b m) -> b m', b=b)  # (b, M)
	return (F.softmax(log_wT, dim=1) * path_ecdll).sum(dim=1)  # (b, M) -> (b,)

def ecdll_latent_full_no_w(hipm, samples_path, time_path, context):
	b, M, t_steps, *_ = samples_path.shape
	device = samples_path.device
	path_ecdll = 0

	K = context['obs_times'].shape[1] - hipm.lag_len # we need to account for padding
	step_size = int((t_steps-1)/(K+1)) # this is 1 / dt

	batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, M)
	particle_idx = torch.arange(M, device=device).unsqueeze(0).expand(b, M)
	for i in range(t_steps - 1):
		t_idx = torch.tensor([i], device=device).unsqueeze(1).expand(b, M)
		t = time_path[batch_idx, particle_idx, t_idx]
		zt = samples_path[batch_idx, particle_idx, t_idx]
		t_next = time_path[batch_idx, particle_idx, t_idx + 1]
		zt_next = samples_path[batch_idx, particle_idx, t_idx + 1]

		t = rearrange(t, 'b m ... -> (b m) ...', b=b)
		zt = rearrange(zt, 'b m ... -> (b m) ...', b=b)
		t_next = rearrange(t_next, 'b m ... -> (b m) ...', b=b)
		zt_next = rearrange(zt_next, 'b m ... -> (b m) ...', b=b)
	
		k = torch.tensor([i // step_size], device=device).repeat_interleave(b*M, dim=0)
		context_segment = hipm.get_context_segment(context, k)
		path_ecdll = path_ecdll + log_p_zt_given_zs(
			zt, zt_next,
			log_rates = hipm.get_log_out_rates(
				log_out_rates=hipm.log_out_rates_model(t, zt, context_segment), 
				zt=zt, 
				context=context_segment
			),
			dt = t_next - t
		)
	path_ecdll = rearrange(path_ecdll, '(b m) -> b m', b=b)  # (b, M)
	return (path_ecdll).mean(dim=1)  # (b, M) -> (b,)

def ce_latent_full(hipm, samples_path, time_path, log_weights, context):
	b, M, t_steps, *_ = samples_path.shape
	device = samples_path.device
	path_ce = 0
	log_wT = log_weights[:, :, -1]  # (b, M)

	K = context['obs_times'].shape[1] - hipm.lag_len # we need to account for padding
	step_size = int((t_steps-1)/(K+1)) # this is 1 / dt

	batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, M)
	particle_idx = torch.arange(M, device=device).unsqueeze(0).expand(b, M)
	for i in range(t_steps - 1):
		t_idx = torch.tensor([i], device=device).unsqueeze(1).expand(b, M)
		t = time_path[batch_idx, particle_idx, t_idx]
		zt = samples_path[batch_idx, particle_idx, t_idx]
		t_next = time_path[batch_idx, particle_idx, t_idx + 1]
		zt_next = samples_path[batch_idx, particle_idx, t_idx + 1]

		t = rearrange(t, 'b m ... -> (b m) ...', b=b)
		zt = rearrange(zt, 'b m ... -> (b m) ...', b=b)
		t_next = rearrange(t_next, 'b m ... -> (b m) ...', b=b)
		zt_next = rearrange(zt_next, 'b m ... -> (b m) ...', b=b)
	
		k = torch.tensor([i // step_size], device=device).repeat_interleave(b*M, dim=0)
		context_segment = hipm.get_context_segment(context, k)
		trans_probs = hipm.get_transition_probs(
			zt=zt,
			log_out_rates=hipm.log_out_rates_model(t, zt, context_segment),
			dt=t_next - t,
			context=context_segment
		)
		path_ce = path_ce + (zt_next * (trans_probs + 1e-12).log()).sum(dim=tuple(range(1, zt_next.dim())))
	path_ce = rearrange(path_ce, '(b m) -> b m', b=b)  # (b, M)
	return (F.softmax(log_wT, dim=1) * path_ce).sum(dim=1)  # (b, M) -> (b,)

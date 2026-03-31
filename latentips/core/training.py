import torch
from einops import rearrange

from .utils import repeat_M_times
from .losses import (
    dre_loss, 
    rev_kl_loss, 
    q0_loss, 
    q0_encoder_loss,
    ecdll_init, 
    ecdll_latent, 
    ecdll_obs,
    ecdll_latent_no_w, 
    ecdll_latent_full,
    ce_latent_full,
    ecdll_latent_full_no_w,
    ecdll_obs_now
)

# Samplers for sleep phase updates 

def get_p_z_samples(hipm, context, dt, M, return_negatives=False, pad=True):
    """
    Sample Z_{[0,T]} from the prior distribution.
    """
    if return_negatives:
        context_copy = repeat_M_times(context.copy(), int(2*M))
        zs, ts, _, _ = hipm.sample_trajectory(context_copy, dt=dt, q_type="prior", pad=pad)
        samples_path, neg_samples_path = zs[:, ::2, ...], zs[:, 1::2, ...]
        time_path = ts[:, ::2]
        return samples_path, time_path, neg_samples_path
    else:
        context_copy = repeat_M_times(context.copy(), M)
        # M samples from forward model
        samples_path, time_path, _, _ = hipm.sample_trajectory(context_copy, dt=dt, q_type="prior", pad=pad)
        return samples_path, time_path, None

def get_p_star_x_z_samples(hipm, context, dt, M, return_negatives=False, pad=True):
    """
    Sample from the forward model using prior and emission distributions.
    """
    _, K, *_ = context['obs_times'].shape
    
    with torch.no_grad():
        samples_path, time_path, neg_samples_path = get_p_z_samples(
            hipm, context, dt, M, return_negatives=return_negatives, pad=pad
        )

    context = repeat_M_times(context, M)
    obs_states, obs_times = hipm.sample_obs_states_and_times(K, samples_path, time_path, context)
    
    context['obs_states'] = obs_states
    context['obs_times'] = obs_times

    if hipm.full_context is False:
        context = hipm.pad_batch(context)
    
    return samples_path, time_path, context, neg_samples_path

def get_q_smc_z_samples(hipm, context, dt, M, 
                        return_one: bool = False, alpha: float = 1.0, 
                        smc: bool = True, twisted: bool = True, q_type: str = "inf_optimal"
                        ) -> tuple:
    """
    SMC sampling using twisted targets and twist-induced proposal.

    If return_one=False (default): returns per-particle outputs with shapes (B, M, T, ...)
    If return_one=True: samples ONE particle index per minibatch using the final log weights
                        and returns shapes (B, T, ...)

    Returns:
        samples_path, time_path, log_weights, context_out
    """
    pad = 1 - hipm.full_context

    with torch.no_grad():
        samples_path, time_path, log_weights, *_ = hipm.sample_trajectory(
            context, dt=dt, q_type=q_type, pad=pad, alpha=alpha,
            smc=smc, twisted=twisted, M=M, return_sample=True, lagged=True
        )

    # reshape to (B, M, T, ...)
    samples_path = rearrange(samples_path, 't (b m) ... -> b m t ...', m=M)
    time_path    = rearrange(time_path,    't (b m)    -> b m t',     m=M)
    log_weights  = rearrange(log_weights,  't (b m)    -> b m t',     m=M)

    if not return_one:
        # keep original behavior (and context repeated M times to match shapes)
        context_out = repeat_M_times(context, M)
        return samples_path, time_path, log_weights, context_out

    # ---- return_one=True path: pick ONE particle per minibatch using final log-weights ----
    # final step log-weights per (b, m)
    last_logw = log_weights[..., -1]  # (B, M)

    # sample an m* ~ Categorical(proportional to exp(last_logw[b, :])) independently per b
    m_idx = torch.distributions.Categorical(logits=last_logw).sample()  # (B,)

    # fancy-index select along the particle dimension
    B = samples_path.size(0)
    b_idx = torch.arange(B, device=samples_path.device)

    samples_one = samples_path[b_idx, m_idx, ...]  # (B, T, ...)
    times_one   = time_path[b_idx,    m_idx, ...]  # (B, T)
    lws_one     = log_weights[b_idx,  m_idx, ...]  # (B, T)
    # Make shapes consistent
    samples_one, times_one, lws_one = samples_one.unsqueeze(1), times_one.unsqueeze(1), lws_one.unsqueeze(1)

    # for one-per-batch outputs, return the original (non-repeated) context
    context_out = context
    return samples_one, times_one, lws_one, context_out

# Get a single timestep from a trajectory

def sample_timestep_wake(hipm, samples_path, time_path, context, neg_samples_path=None, log_weights=None, single_particle=False):
    """
    Sample a random timestep from the trajectory.
    Since we are in the wake phase, we ensure time slices for each element in the batch is the same for all particles.
    """
    b, M, t_steps, *_ = samples_path.shape
    
    K = context['obs_times'].shape[1] - hipm.lag_len # we need to account for padding
    # step_size = int((t_steps-1)/(K+1)) # this is 1 / dt


    ####
    # --- detect whether we skipped the first (k=0) segment due to Δt=0 ---
    c0 = hipm.get_context_segment(context, 0)
    eps = 1e-12
    first_is_zero = c0['t_next'][:, 0].max() <= eps
    k_start = 1 if first_is_zero else 0  # first simulated segment index
    num_sim_segments = K + (0 if first_is_zero else 1)  # segments actually simulated

    # --- detect whether we skipped the last (K-th) segment ---
    cK = hipm.get_context_segment(context, K)
    last_is_zero = (cK['t_next'][:, 0] - cK['t_prev']).abs().max() <= eps
    num_sim_segments -= 1 if last_is_zero else 0

    # sanity: derive true step_size from the recorded path length
    # t_steps = 1 (initial row) + num_sim_segments * step_size
    assert (t_steps - 1) % num_sim_segments == 0, \
        f"t_steps={t_steps} inconsistent with num_sim_segments={num_sim_segments}"
    step_size = (t_steps - 1) // num_sim_segments  # == int(1/dt)

    ####

    t_idx = torch.randint(0, t_steps - 1, (b,), device=samples_path.device) # Randomly sample a timestep index
    # k = t_idx // step_size # s is latent time idx, going from 0 to K*step_size-1
    k = k_start + (t_idx - 1) // step_size  # shape (bM,), in [k_start .. K]

    b, M, *_ = samples_path.shape
    device = samples_path.device

    batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, M)
    particle_idx = torch.arange(M, device=device).unsqueeze(0).expand(b, M)
    t_idx = t_idx.unsqueeze(1).expand(b, M)

    t = time_path[batch_idx, particle_idx, t_idx]
    zt = samples_path[batch_idx, particle_idx, t_idx]
    log_wt = log_weights[batch_idx, particle_idx, t_idx] if log_weights is not None else None
    
    t = rearrange(t, 'b m ... -> (b m) ...', b=b)
    zt = rearrange(zt, 'b m ... -> (b m) ...', b=b)
    if neg_samples_path is not None:
        zt_neg = neg_samples_path[batch_idx, particle_idx, t_idx]
        zt_neg = rearrange(zt_neg, 'b m ... -> (b m) ...', b=b)
    else:
        zt_neg = None

    k = k.repeat_interleave(M, dim=0) 
    context_segment = hipm.get_context_segment(context, k)

    t_next = time_path[batch_idx, particle_idx, t_idx + 1]
    zt_next = samples_path[batch_idx, particle_idx, t_idx + 1]
    t_next = rearrange(t_next, 'b m ... -> (b m) ...', b=b)
    zt_next = rearrange(zt_next, 'b m ... -> (b m) ...', b=b)
    return t, t_next, zt, zt_next, context_segment, log_wt, zt_neg

def sample_timestep_sleep(hipm, samples_path, time_path, context, neg_samples_path=None):
    """
    Sample a random microstep index t_idx (avoid the initial row),
    map it to the correct segment index k, and return the slice.
    Works both when the first segment (k=0) has Δt=0 (skipped) and when it doesn't.
    """
    t_steps, bM, *_ = samples_path.shape
    device = samples_path.device
    batch_idx = torch.arange(bM, device=device)

    # K is the number of *observation* segments excluding the padding
    K = context['obs_times'].shape[1] - hipm.lag_len

    # --- detect whether we skipped the first (k=0) segment due to Δt=0 ---
    c0 = hipm.get_context_segment(context, 0)
    eps = 1e-12
    first_is_zero = c0['t_next'][:, 0].max() <= eps
    k_start = 1 if first_is_zero else 0  # first simulated segment index
    num_sim_segments = K + (0 if first_is_zero else 1)  # segments actually simulated

    # --- detect whether we skipped the last (K-th) segment ---
    cK = hipm.get_context_segment(context, K)
    last_is_zero = (cK['t_next'][:, 0] - cK['t_prev']).abs().max() <= eps
    num_sim_segments -= 1 if last_is_zero else 0

    # sanity: derive true step_size from the recorded path length
    # t_steps = 1 (initial row) + num_sim_segments * step_size
    assert (t_steps - 1) % num_sim_segments == 0, \
        f"t_steps={t_steps} inconsistent with num_sim_segments={num_sim_segments}"
    step_size = (t_steps - 1) // num_sim_segments  # == int(1/dt)

    # avoid sampling the initial row (idx=0), since we also return t_next = idx+1
    t_idx = torch.randint(1, t_steps - 1, (bM,), device=device)  # [1 .. t_steps-2]
    # linear microstep counter (1-based in the trajectory writer)

    # map timestep -> segment id
    k = k_start + (t_idx - 1) // step_size  # shape (bM,), in [k_start .. K]

    # slice time/state at t_idx and t_idx+1
    t      = time_path[t_idx,     batch_idx]      # (bM,)
    t_next = time_path[t_idx + 1, batch_idx]      # (bM,)
    zt     = samples_path[t_idx,  batch_idx]      # (bM, *site_shape, S)
    zt_next= samples_path[t_idx + 1, batch_idx]   # (bM, *site_shape, S)
    zt_neg = neg_samples_path[t_idx, batch_idx] if neg_samples_path is not None else None

    # build consistent context segment
    context_segment = hipm.get_context_segment(context, k)

    return t, t_next, zt, zt_next, context_segment, zt_neg

def sample_obs_timestep_wake(hipm, samples_path, time_path, context, log_weights=None):
    """
    Sample a random observation timestep from the trajectory.
    Since we are in the wake phase, we ensure time slices for each element in the batch is the same for all particles.
    """
    b, M, t_steps, *_ = samples_path.shape
    K = context['obs_times'].shape[1] - hipm.lag_len # we need to account for padding
    step_size = int((t_steps-1)/(K+1)) # this is 1 / dt
    
    k = torch.randint(0, K, (b,), device=samples_path.device)  # Randomly sample an observation index
    t_idx = (1 + k) * step_size - 1  # Observation time index
    k = k.repeat_interleave(M, dim=0)  # Repeat for each particle

    device = samples_path.device
    batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, M)
    particle_idx = torch.arange(M, device=device).unsqueeze(0).expand(b, M)
    t_idx = t_idx.unsqueeze(1).expand(b, M)

    t_obs = time_path[batch_idx, particle_idx, t_idx]
    zt_obs = samples_path[batch_idx, particle_idx, t_idx]
    t_obs = rearrange(t_obs, 'b m ... -> (b m) ...', b=b)
    zt_obs = rearrange(zt_obs, 'b m ... -> (b m) ...', b=b)
    context_obs = hipm.get_context_segment(context, k)
    if log_weights is not None:
        log_wt_obs = log_weights[batch_idx, particle_idx, t_idx]
    else:
        log_wt_obs = None
    return t_obs, zt_obs, context_obs, log_wt_obs

# Initial samples

def get_initial_samples_wake(hipm, samples_path, context, log_weights, single_particle=False):
    # shape is (B, M, T, ...)
    b, M, t_steps, *_ = samples_path.shape
    z0 = samples_path[:, :, 0, ...]
    z0 = rearrange(z0, 'b m ... -> (b m) ...', b=b)  # Flatten batch and M dimensions
    context0 = hipm.get_context_segment(context, 0)
    log_w0 = log_weights[:, :, 0]
    return z0, context0, log_w0
    
def get_initial_samples_sleep(hipm, samples_path, context, ):
    # shape is (T, B, M, ...)
    z0 = samples_path[0]
    context0 = hipm.get_context_segment(context, 0)
    return z0, context0

# Training step updates

def psi_sleep_update(loss_type, hipm, samples_path, time_path, context, wandb_log=None, neg_samples_path=None):
    """
    Compute loss to update twist functions (options: DRE, Reverse KL, combo) using samples generated from the forward model.
    """
    z0, context0 = get_initial_samples_sleep(hipm, samples_path, context)
    initial_loss = q0_loss(hipm, z0, context0)
    if hipm.init_encoder is not None:
        initial_loss = initial_loss + q0_encoder_loss(hipm, z0, context0)

    loss_dre = loss_rev_kl = torch.tensor(0.0, device=samples_path.device)
    if loss_type == 'dre':
        t, _, zt, _, context_segment, zt_neg = sample_timestep_sleep(hipm, samples_path, time_path, context, neg_samples_path=neg_samples_path)
        loss_dre, acc = dre_loss(hipm, t, zt, context_segment, zt_neg=zt_neg)
    elif loss_type == 'rev_kl':
        t, t_next, zt, zt_next, context_segment, _ = sample_timestep_sleep(hipm, samples_path, time_path, context)
        loss_rev_kl, acc = rev_kl_loss(hipm, t, zt, t_next, zt_next, context_segment)
    elif loss_type == 'combo':
        t, t_next, zt, zt_next, context_segment, zt_neg = sample_timestep_sleep(hipm, samples_path, time_path, context, neg_samples_path=neg_samples_path)
        loss_dre, acc = dre_loss(hipm, t, zt, context_segment, zt_neg=zt_neg)
        loss_rev_kl, _ = rev_kl_loss(hipm, t, zt, t_next, zt_next, context_segment)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}. Supported types are 'dre', 'rev_kl', and 'combo'.")
    loss = initial_loss + loss_dre + loss_rev_kl
    if wandb_log is not None:
        wandb_log({
            'initial_loss': initial_loss.item(),
            'dre_loss': loss_dre.item(),
            'rev_kl_loss': loss_rev_kl.item(),
            'accuracy': acc.item() if acc is not None else None
        })
    return loss.mean()

def psi_wake_update(loss_type, hipm, samples_path, time_path, context, log_weights, wandb_log=None, neg_samples_path=None):
    """
    Compute loss to update twist functions (options: DRE, Reverse KL, combo) using samples generated from the SMC proposal.
    """    
    z0, context0, log_w0 = get_initial_samples_wake(hipm, samples_path, context, log_weights)
    initial_loss = q0_loss(hipm, z0, context0, log_w0=log_w0)

    loss_dre = loss_rev_kl = torch.tensor(0.0, device=samples_path.device)
    if loss_type == 'dre':
        t, t_next, zt, zt_next, context_segment, log_wt, zt_neg = sample_timestep_wake(hipm, samples_path, time_path, context, log_weights=log_weights, neg_samples_path=neg_samples_path)
        loss_dre, acc = dre_loss(hipm, t, zt, context_segment, zt_neg=zt_neg, log_wt=log_wt)
    elif loss_type == 'rev_kl':
        t, t_next, zt, zt_next, context_segment, log_wt, _ = sample_timestep_wake(hipm, samples_path, time_path, context, log_weights=log_weights)
        loss_rev_kl, acc = rev_kl_loss(hipm, t, zt, t_next, zt_next, context_segment, log_wt=log_wt)
    elif loss_type == 'combo':
        t, t_next, zt, zt_next, context_segment, log_wt, zt_neg = sample_timestep_wake(hipm, samples_path, time_path, context, log_weights=log_weights, neg_samples_path=neg_samples_path)
        loss_dre, acc = dre_loss(hipm, t, zt, context_segment, zt_neg=zt_neg, log_wt=log_wt)
        loss_rev_kl, _ = rev_kl_loss(hipm, t, zt, t_next, zt_next, context_segment, log_wt=log_wt)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}. Supported types are 'dre', 'rev_kl', and 'combo'.")
    
    loss = initial_loss + loss_dre + loss_rev_kl
    if wandb_log is not None:
        wandb_log({
            'initial_loss': initial_loss.item(),
            'dre_loss': loss_dre.item(),
            'rev_kl_loss': loss_rev_kl.item(),
            'accuracy': acc.item() if acc is not None else None
        })
    return loss.mean()


def psi_wake_update_no_w(loss_type, hipm, samples_path, time_path, context, log_weights, wandb_log=None, neg_samples_path=None, single_particle=False):
    """
    Compute loss to update twist functions (options: DRE, Reverse KL, combo) using samples generated from the SMC proposal.
    """    
    log_weights = torch.zeros_like(log_weights)
    z0, context0, _ = get_initial_samples_wake(hipm, samples_path, context, log_weights, single_particle=single_particle)
    initial_loss = q0_loss(hipm, z0, context0)

    loss_dre = loss_rev_kl = torch.tensor(0.0, device=samples_path.device)
    if loss_type == 'dre':
        t, t_next, zt, zt_next, context_segment, log_wt, zt_neg = sample_timestep_wake(
            hipm, samples_path, time_path, context, 
            log_weights=log_weights, neg_samples_path=neg_samples_path,
            single_particle=single_particle
        )
        loss_dre, acc = dre_loss(hipm, t, zt, context_segment, zt_neg=zt_neg, log_wt=log_wt)
    elif loss_type == 'rev_kl':
        t, t_next, zt, zt_next, context_segment, log_wt, _ = sample_timestep_wake(
            hipm, samples_path, time_path, context, log_weights=log_weights,
            single_particle=single_particle
        )
        loss_rev_kl, acc = rev_kl_loss(hipm, t, zt, t_next, zt_next, context_segment, log_wt=log_wt)
    elif loss_type == 'combo':
        t, t_next, zt, zt_next, context_segment, log_wt, zt_neg = sample_timestep_wake(
            hipm, samples_path, time_path, context, 
            log_weights=log_weights, neg_samples_path=neg_samples_path,
            single_particle=single_particle
        )
        loss_dre, acc = dre_loss(hipm, t, zt, context_segment, zt_neg=zt_neg, log_wt=log_wt)
        loss_rev_kl, _ = rev_kl_loss(hipm, t, zt, t_next, zt_next, context_segment, log_wt=log_wt)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}. Supported types are 'dre', 'rev_kl', and 'combo'.")
    
    loss = initial_loss + loss_dre + loss_rev_kl
    if wandb_log is not None:
        wandb_log({
            'initial_loss': initial_loss.item(),
            'dre_loss': loss_dre.item(),
            'rev_kl_loss': loss_rev_kl.item(),
            'accuracy': acc.item() if acc is not None else None
        })
    return loss.mean()

def theta_wake_update(hipm, samples_path, time_path, context, log_weights, wandb_log=None, approx_type='mc'):
    """
    Compute loss to update the forward model parameters.
    """
    _, context0, log_w0 = get_initial_samples_wake(hipm, samples_path, context, log_weights)
    ecdll_init_loss = - ecdll_init(hipm, context0, log_w0).mean()
    log_wT = log_weights[:, :, -1]
    if approx_type == 'mc':
        t_lat, t_next, zt_lat, zt_next, context_lat, _, _ = sample_timestep_wake(hipm, samples_path, time_path, context, log_weights=log_weights)
        ecdll_latent_loss = - ecdll_latent(hipm, t_lat, zt_lat, t_next, zt_next, context_lat, log_wt=log_wT).mean()
    elif approx_type == 'full':
        ecdll_latent_loss = - ecdll_latent_full(hipm, samples_path, time_path, log_weights, context).mean()
    elif approx_type == 'trans_probs':
        ecdll_latent_loss = - ce_latent_full(hipm, samples_path, time_path, log_weights, context).mean()
    _, zt_obs, context_obs, _ = sample_obs_timestep_wake(hipm, samples_path, time_path, context, log_weights=log_weights)
    ecdll_obs_loss = - ecdll_obs(hipm, zt_obs, context_obs, log_wt=log_wT).mean()

    loss = ecdll_init_loss + ecdll_latent_loss + ecdll_obs_loss
    if wandb_log is not None:
        wandb_log({
            'ecdll_init_loss': ecdll_init_loss.item(),
            'ecdll_latent_loss': ecdll_latent_loss.item(),
            'ecdll_obs_loss': ecdll_obs_loss.item()
        })
    return loss

def theta_wake_update_no_w(hipm, samples_path, time_path, context, log_weights, wandb_log=None, approx_type='mc'):
    """
    Compute loss to update the forward model parameters.
    """
    _, context0, log_w0 = get_initial_samples_wake(hipm, samples_path, context, log_weights)
    ecdll_init_loss = - ecdll_init(hipm, context0, log_w0).mean()
    
    if approx_type == 'mc':
        t_lat, t_next, zt_lat, zt_next, context_lat, _, _ = sample_timestep_wake(hipm, samples_path, time_path, context, log_weights=log_weights)
        ecdll_latent_loss = - ecdll_latent_no_w(hipm, t_lat, zt_lat, t_next, zt_next, context_lat).mean()
    elif approx_type == 'full':
        ecdll_latent_loss = - ecdll_latent_full_no_w(hipm, samples_path, time_path, context).mean()
    _, zt_obs, context_obs, _ = sample_obs_timestep_wake(hipm, samples_path, time_path, context, log_weights=log_weights)
    ecdll_obs_loss = - ecdll_obs_now(hipm, zt_obs, context_obs).mean()

    loss = ecdll_init_loss + ecdll_latent_loss + ecdll_obs_loss
    if wandb_log is not None:
        wandb_log({
            'ecdll_init_loss': ecdll_init_loss.item(),
            'ecdll_latent_loss': ecdll_latent_loss.item(),
            'ecdll_obs_loss': ecdll_obs_loss.item()
        })
    return loss

def psi_sleep_train_step(hipm, psi_optimizer, context, dt, M, n_steps_per_trajectory=1, loss_type='dre', wandb_log=None,grad_clip_value=None,):
    # Sleep phase updates for psi
    return_negatives = True if loss_type in ['dre', 'combo'] else False
    samples_path, time_path, new_context, neg_samples_path = get_p_star_x_z_samples(hipm, context, dt, M, return_negatives=return_negatives)
    for _ in range(n_steps_per_trajectory):
        psi_optimizer.zero_grad()
        loss = psi_sleep_update(loss_type, hipm, samples_path, time_path, new_context, wandb_log=wandb_log, neg_samples_path=neg_samples_path)
        loss.backward()
        if grad_clip_value is not None:
            torch.nn.utils.clip_grad_norm_(psi_optimizer.param_groups[0]['params'], grad_clip_value)
            
        psi_optimizer.step()
    return loss


def wake_sleep_train_step(
        hipm, 
        psi_optimizer, 
        theta_optimizer, 
        context, 
        dt, 
        M, 
        n_updates_per_phase=1, 
        n_steps_per_trajectory=1, 
        loss_type='dre', 
        wandb_log=None, 
        approx_type='mc',
        grad_clip_value=None,
        pad=True
    ):
    return_negatives = True if loss_type in ['dre', 'combo'] else False
    # Sleep phase updates for psi
    for _ in range(n_updates_per_phase):
        samples_path, time_path, new_context, neg_samples_path = get_p_star_x_z_samples(hipm, context, dt, M, return_negatives=return_negatives, pad=pad)
        for _ in range(n_steps_per_trajectory):
            psi_optimizer.zero_grad()
            loss = psi_sleep_update(loss_type, hipm, samples_path, time_path, new_context, wandb_log=wandb_log, neg_samples_path=neg_samples_path)
            loss.backward()
            if grad_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(psi_optimizer.param_groups[0]['params'], grad_clip_value)
            psi_optimizer.step()

    # Wake phase updates for theta
    for _ in range(n_updates_per_phase):
        samples_path, time_path, log_weights, new_context = get_q_smc_z_samples(hipm, context, dt, M)
        for _ in range(n_steps_per_trajectory):
            theta_optimizer.zero_grad()
            loss = theta_wake_update(hipm, samples_path, time_path, new_context, log_weights, wandb_log=wandb_log, approx_type=approx_type)
            loss.backward()
            if grad_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(theta_optimizer.param_groups[0]['params'], grad_clip_value)
            theta_optimizer.step()

def wake_train_step(hipm, theta_optimizer, context, dt, M, n_steps_per_trajectory=1, wandb_log=None, approx_type='mc', alpha=1.0):
    
    samples_path, time_path, log_weights, new_context = get_q_smc_z_samples(hipm, context, dt, M, alpha=alpha, return_one=True)

    for _ in range(n_steps_per_trajectory):
        # Wake phase updates for theta
        theta_optimizer.zero_grad()
        loss = theta_wake_update(hipm, samples_path, time_path, new_context, log_weights, wandb_log=wandb_log, approx_type=approx_type)
        loss.backward()
        theta_optimizer.step()

def wake_train_step_no_w(hipm, theta_optimizer, context, 
                         dt, M, smc=True, twisted=True,
                         q_type='inf_optimal',
                         n_steps_per_trajectory=1, wandb_log=None, 
                         approx_type='mc', alpha=1.0):
    
    samples_path, time_path, log_weights, new_context = get_q_smc_z_samples(
        hipm, context, dt, M, return_one=True, alpha=alpha, smc=smc, twisted=twisted, q_type=q_type
    )

    for _ in range(n_steps_per_trajectory):
        # Wake phase updates for theta
        theta_optimizer.zero_grad()
        loss = theta_wake_update_no_w(hipm, samples_path, time_path, new_context, log_weights, wandb_log=wandb_log, approx_type=approx_type)
        loss.backward()
        theta_optimizer.step()

def wake_wake_train_step(
        hipm, 
        psi_optimizer, 
        theta_optimizer, 
        context, 
        dt, 
        M, 
        n_updates_per_phase=1, 
        n_steps_per_trajectory=1, 
        loss_type='dre', 
        wandb_log=None, 
        approx_type='mc',
        grad_clip_value=None
    ):
    
    if loss_type in ['dre', 'combo']:
        _, _, neg_samples_path = get_p_z_samples(hipm, context, dt, M, return_negatives=True)
        neg_samples_path = rearrange(neg_samples_path, 't (b m) ... -> b m t ...', m=M)
    else:
        neg_samples_path = None
    
    samples_path, time_path, log_weights, new_context = get_q_smc_z_samples(hipm, context, dt, M)

    for _ in range(n_updates_per_phase):
        # Wake phase updates for psi
        for _ in range(n_steps_per_trajectory):
            psi_optimizer.zero_grad()
            loss = psi_wake_update(loss_type, hipm, samples_path, time_path, new_context, log_weights, wandb_log=wandb_log, neg_samples_path=neg_samples_path)
            loss.backward()
            if grad_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(psi_optimizer.param_groups[0]['params'], grad_clip_value)
            psi_optimizer.step()

        # Wake phase updates for theta
        for _ in range(n_steps_per_trajectory):
            theta_optimizer.zero_grad()
            loss = theta_wake_update(hipm, samples_path, time_path, new_context, log_weights, wandb_log=wandb_log, approx_type=approx_type)
            loss.backward()
            if grad_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(theta_optimizer.param_groups[0]['params'], grad_clip_value)
            theta_optimizer.step()


def wake_wake_train_step_no_w(
        hipm, 
        psi_optimizer, 
        theta_optimizer, 
        context, 
        dt, 
        M, 
        n_updates_per_phase=1, 
        n_steps_per_trajectory=1, 
        loss_type='dre', 
        wandb_log=None, 
        approx_type='mc',
        grad_clip_value=None
    ):
    
    if loss_type in ['dre', 'combo']:
        _, _, neg_samples_path = get_p_z_samples(hipm, context, dt, M, return_negatives=True)
        neg_samples_path = rearrange(neg_samples_path, 't (b m) ... -> b m t ...', m=M)
    else:
        neg_samples_path = None
    
    samples_path, time_path, log_weights, new_context = get_q_smc_z_samples(hipm, context, dt, M)

    for _ in range(n_updates_per_phase):
        # Wake phase updates for psi
        for _ in range(n_steps_per_trajectory):
            psi_optimizer.zero_grad()
            loss = psi_wake_update_no_w(loss_type, hipm, samples_path, time_path, new_context, log_weights, wandb_log=wandb_log, neg_samples_path=neg_samples_path)
            loss.backward()
            if grad_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(psi_optimizer.param_groups[0]['params'], grad_clip_value)
            psi_optimizer.step()

        # Wake phase updates for theta
        for _ in range(n_steps_per_trajectory):
            theta_optimizer.zero_grad()
            loss = theta_wake_update_no_w(hipm, samples_path, time_path, new_context, log_weights.detach(), wandb_log=wandb_log, approx_type=approx_type)
            loss.backward()
            if grad_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(theta_optimizer.param_groups[0]['params'], grad_clip_value)
            theta_optimizer.step()

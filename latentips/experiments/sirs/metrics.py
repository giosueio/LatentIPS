from einops import rearrange
import torch
from tqdm import tqdm



def obs_acc_table(device, model, dataset_test, test_loader, custom_mask=None, n_samples=10, dt=0.02, M=20, ess_min_percent=0.5, alpha=1.):
    def compute_obs_acc(dataset, batch, q_type="prior", twisted=False, dt=0.02, M = 20, smc = True, ess_min_percent=0.5, alpha=1.):
        idx = batch['idx'].item()
        traj = dataset.get_full_trajectory(idx)
        times_full = traj.times
        times_full = torch.cat([times_full, dataset.T * torch.ones(1, device=times_full.device)])
        states_full = traj.states
        states_full = torch.cat([states_full, states_full[-1].unsqueeze(0)])

        # generate samples
        device = batch['obs_states'].device
        context = {k: v.to(device) for k, v in batch.items()}
        if custom_mask is not None:
            context['mask'] = custom_mask
        batch_idx = torch.arange(context['obs_states'].shape[0], device=device)
        context['sir_params'] = torch.stack([
            p.clone() for p in model.log_out_rates_model.parameters()
        ]).unsqueeze(0).expand(batch_idx.shape[0], -1)

        S_paths = []
        I_paths = []
        R_paths = []
        accuracy = []
        ess = []
        
        with torch.no_grad():
            # pad = True if i == 0 else False
            out = model.sample_trajectory(context.copy(), dt=dt, q_type=q_type, pad=True,
                                                smc=smc, twisted=twisted, M=M, return_sample=True,
                                                ess_min_percent=ess_min_percent, alpha=alpha)
            samples_path, time_path = out[0], out[1]
            samples_path, time_path = samples_path.squeeze(1).cpu(), time_path.squeeze(1).cpu()
            ess.append(out[3])
                
            S_samples = (samples_path.argmax(-1) == 0).sum(-1).cpu()
            I_samples = (samples_path.argmax(-1) == 1).sum(-1).cpu()
            R_samples = (samples_path.argmax(-1) == 2).sum(-1).cpu()

            K = context['obs_states'].squeeze(0).shape[0] + 1
            samples_segments = rearrange(samples_path.argmax(-1)[1:], '(K n) m d -> K n m d', K=K)
            time_segments = rearrange(time_path[1:], '(K n) m -> K n m', K=K)
            samples_at_obs = samples_segments[:,-1]
            time_at_obs = time_segments[:,-1]
            indices = torch.searchsorted(times_full, time_at_obs[:,0], right=True) 
            indices = torch.clamp(indices, 0, times_full.shape[0]-1)
            states_at_obs = states_full[indices]
            acc = (states_at_obs.unsqueeze(1) == samples_at_obs).float().mean(-1).cpu()

            S_paths.append(S_samples)
            I_paths.append(I_samples)
            R_paths.append(R_samples)
            accuracy.append(acc)

        accuracy = torch.stack(accuracy).float()
        accuracy = rearrange(accuracy, 'n K m -> (m n) K')
        ess = torch.stack(ess).float()

        avg_acc = accuracy.mean()
        avg_ess = ess.mean()
        return avg_acc, avg_ess

    accuracy = []
    ess = []
    for i in tqdm(range(n_samples)):
        batch = next(iter(test_loader))
        which = 0
        batch = {k: v.to(device)[which:which+1] for k, v in batch.items()}

        avg_acc0, avg_ess0 = compute_obs_acc(dataset_test, batch, q_type="prior", dt=dt, M=M, smc=False, alpha=alpha)
        avg_acc1, avg_ess1 = compute_obs_acc(dataset_test, batch, q_type="prior", twisted=False, dt=dt, M=M, smc=True, ess_min_percent=ess_min_percent, alpha=alpha)
        avg_acc2, avg_ess2 = compute_obs_acc(dataset_test, batch, q_type="prior", twisted=True, dt=dt, M=M, smc=True, ess_min_percent=ess_min_percent, alpha=alpha)

        avg_acc3, avg_ess3 = compute_obs_acc(dataset_test, batch, q_type="inf_optimal", dt=dt, M=M, smc=False, alpha=alpha)
        avg_acc4, avg_ess4 = compute_obs_acc(dataset_test, batch, q_type="inf_optimal", twisted=False, dt=dt, M=M, smc=True, ess_min_percent=ess_min_percent, alpha=alpha)
        avg_acc5, avg_ess5 = compute_obs_acc(dataset_test, batch, q_type="inf_optimal", twisted=True, dt=dt, M=M, smc=True, ess_min_percent=ess_min_percent, alpha=alpha)

        accuracy.append([
            avg_acc0.item(), avg_acc1.item(), avg_acc2.item(),
            avg_acc3.item(), avg_acc4.item(), avg_acc5.item(),
        ])

        ess.append([
            avg_ess0.item(), avg_ess1.item(), avg_ess2.item(),
            avg_ess3.item(), avg_ess4.item(), avg_ess5.item(),
        ])
    # Calculate error rates (mean and std dev)
    error_means = [torch.tensor([1-a[i] for a in accuracy]).mean().item() for i in range(6)]
    error_stds = [torch.tensor([1-a[i] for a in accuracy]).std().item() for i in range(6)]

    # Calculate ESS % (mean and std dev)
    ess_means = [torch.tensor([e[i]/M*100 for e in ess]).mean().item() for i in range(6)]
    ess_stds = [torch.tensor([e[i]/M*100 for e in ess]).std().item() for i in range(6)]

    labels = ['Prior', 'Prior PF', 'Prior twisted', 'Inf optimal', 'Inf optimal PF', 'Inf optimal twisted']

    # --- 2. Print the formatted tables (CSV) ---

    # Print Error Rate table
    print("Average Error Rate")
    print("Metric,Mean,Std Dev") # Header row
    for i in range(len(labels)):
        print(f'{labels[i]},{error_means[i]},{error_stds[i]}')

    print() # Add a blank line for spacing

    # Print ESS % table
    print("Average ESS %")
    print("Metric,Mean,Std Dev") # Header row
    for i in range(len(labels)):
        print(f'{labels[i]},{ess_means[i]},{ess_stds[i]}')



import torch
import torch.nn.functional as F
import pandas as pd
from einops import rearrange
from tqdm import tqdm


@torch.no_grad()
def traj_prob_metrics_table_batched(
    device, model, dataset_test, test_loader, custom_mask=None,
    dt=0.02, M=20, ess_min_percent=0.5, alpha=1.0,
    smoothing_epsilon=1e-4,
):
    """
    Computes time-weighted metrics over full latent trajectories and returns a tidy table.

    Metrics:
      - Negative Log-Likelihood (NLL)
      - Brier score
      - Total Variation (TV) error (1 - p_true)

    Aggregation:
      * per-time per-node
      * integrated with Δt from model.time_path
      * averaged over nodes, then over batch items
      * summarized across loader batches (each batch = one 'sample' for SE)

    Returns:
      pandas.DataFrame with columns:
        ['metric', 'config', 'mean', 'std', 'se', 'n']
    """

    S = model.s
    Tw = float(dataset_test.T)

    def compute_truth_and_marginals(dataset, batch, q_type="prior", twisted=False,
                                    dt=0.02, M=20, smc=True, ess_min_percent=0.5, alpha=1.0):
        # ----- Build context (batched) -----
        context = {k: v.to(device) for k, v in batch.items()}
        if custom_mask is not None:
            context['mask'] = custom_mask
        B = context['obs_states'].shape[0]
        context['sir_params'] = torch.stack(
            [p.clone() for p in model.log_out_rates_model.parameters()]
        ).unsqueeze(0).expand(B, -1)

        # ----- Sample trajectories (batched) -----
        samples_path, time_path, log_weights, ess_vec = model.sample_trajectory(
            context.copy(), dt=dt, q_type=q_type, pad=True,
            smc=smc, twisted=twisted, M=M, return_sample=True,
            ess_min_percent=ess_min_percent, alpha=alpha
        )[:4]
        # shapes:
        # samples_path: [Tlen+1, B*M, n, S]  (one-hot over S)
        # time_path:    [Tlen+1, B*M]
        # log_weights:  [Tlen+1, B*M]
        # ess_vec:      [Tlen+1]

        # Common evaluation grid (shared across particles); use the first column
        times_eval = time_path[:, 0]                         # [Tlen+1] on device
        dt_vec = (times_eval[1:] - times_eval[:-1])          # [Tlen]
        Tlen = dt_vec.shape[0]

        # ----- Vectorized ground-truth lookup via offset trick -----
        idx_list = batch['idx'].detach().cpu().tolist()
        dev = times_eval.device

        times_list, states_list, lengths = [], [], []
        for idx_i in idx_list:
            traj = dataset.get_full_trajectory(idx_i)
            t_full = torch.cat([traj.times.to(dev), torch.tensor([Tw], device=dev)])
            s_full = torch.cat([traj.states.to(dev), traj.states[-1:].to(dev)])
            times_list.append(t_full)
            states_list.append(s_full)
            lengths.append(t_full.numel())
        lengths = torch.tensor(lengths, device=dev, dtype=torch.long)
        starts  = torch.cat([torch.tensor([0], device=dev), torch.cumsum(lengths[:-1], dim=0)])

        # Shift each sequence by a large constant so we can searchsorted once
        shift   = Tw + 1.0
        offsets = shift * torch.arange(len(idx_list), device=dev, dtype=times_eval.dtype)
        bounds_cat_shifted = torch.cat([times_list[b] + offsets[b] for b in range(len(idx_list))], dim=0)
        states_cat         = torch.cat(states_list, dim=0)  # [sumL, n]

        q = times_eval[1:].repeat(len(idx_list)) + offsets.repeat_interleave(Tlen)  # [B*Tlen]
        gidx = torch.searchsorted(bounds_cat_shifted, q, right=True) - 1            # [B*Tlen]
        # clamp inside each block
        min_idx = starts.repeat_interleave(Tlen)
        max_idx = min_idx + (lengths - 1).repeat_interleave(Tlen)
        gidx = torch.clamp(gidx, min=min_idx, max=max_idx)

        true_states = states_cat[gidx].view(len(idx_list), Tlen, -1).permute(1, 0, 2)  # [Tlen, B, n]

        # ----- Particle weights and per-time marginals over S -----
        one_hot = samples_path[1:]                    # [Tlen, B*M, n, S]
        lw      = log_weights[1:]                     # [Tlen, B*M]
        one_hot = rearrange(one_hot, 't (b m) n s -> t b m n s', b=B, m=M).float()
        lw      = rearrange(lw,      't (b m)     -> t b m',     b=B, m=M)

        # importance weights per (t,b): softmax-normalized over M
        w = torch.softmax(lw, dim=2)                  # [Tlen, B, M]
        # (Optionally keep neff for logging, but not for smoothing)
        neff = 1.0 / (w.pow(2).sum(dim=2) + 1e-12)    # [Tlen, B]  # not used for smoothing

        # Expand for broadcasting and form weighted marginals
        w = w[..., None, None]                        # [Tlen, B, M, 1, 1]
        p_hat = (one_hot * w).sum(dim=2)              # [Tlen, B, n, S], sums to 1 over S

        # ----- Fixed-epsilon smoothing (no ESS dependence) -----
        # tilde{p} = (1 - eps) * p_hat + eps * Unif
        eps = float(smoothing_epsilon)
        if eps > 0.0:
            p_hat_sm = (1.0 - eps) * p_hat + eps * (1.0 / S)
        else:
            p_hat_sm = p_hat
        p_hat_sm = p_hat_sm.clamp_min(1e-12)          # numerical guard

        return (dt_vec, true_states.long(), p_hat_sm, ess_vec)

    def reduce_time_weighted_node_mean(metric_node, dt_vec):
        # metric_node: [Tlen, B, n]
        # return scalar: mean_B ( (sum_t dt * mean_n metric) / T )
        per_step_b = metric_node.mean(dim=-1)                # [Tlen, B]
        weighted_b = (per_step_b * dt_vec[:, None]).sum(dim=0) / Tw
        return weighted_b.mean()                              # scalar

    def compute_metrics_for_cfg(dataset, batch, **cfg):
        dt_vec, true_states, p_hat_sm, ess_vec = compute_truth_and_marginals(dataset, batch, **cfg)
        Tlen, B, n, S_ = p_hat_sm.shape
        assert S_ == S

        # p_true at each (t,b,n)
        p_true = torch.gather(p_hat_sm, dim=-1, index=true_states.unsqueeze(-1)).squeeze(-1)  # [Tlen,B,n]

        # NLL
        nll_node = (-p_true.log())                                   # [Tlen,B,n]
        nll = reduce_time_weighted_node_mean(nll_node, dt_vec)

        # TV error vs delta truth: 1 - p_true
        tv_node = (1.0 - p_true)                                     # [Tlen,B,n]
        tv = reduce_time_weighted_node_mean(tv_node, dt_vec)

        # Brier score
        y_onehot = F.one_hot(true_states, num_classes=S).float()     # [Tlen,B,n,S]
        brier_node = ((p_hat_sm - y_onehot) ** 2).sum(dim=-1)        # [Tlen,B,n]
        brier = reduce_time_weighted_node_mean(brier_node, dt_vec)

        return {"nll": nll.item(), "tv": tv.item(), "brier": brier.item()}

    # ----- Run once per loader batch for six configurations -----
    results = {"nll": [], "tv": [], "brier": []}
    labels = [
        'Prior PF', 'Prior twisted',
        'Inf optimal', 'Inf optimal PF', 'Inf optimal twisted',
    ]

    for batch in tqdm(test_loader):
        cfgs = [
            dict(q_type="prior",       dt=dt, M=M, smc=True,  twisted=False, ess_min_percent=ess_min_percent, alpha=alpha),
            dict(q_type="prior",       dt=dt, M=M, smc=True,  twisted=True,  ess_min_percent=ess_min_percent, alpha=alpha),
            dict(q_type="inf_optimal", dt=dt, M=M, smc=False, alpha=alpha),
            dict(q_type="inf_optimal", dt=dt, M=M, smc=True,  twisted=False, ess_min_percent=ess_min_percent, alpha=alpha),
            dict(q_type="inf_optimal", dt=dt, M=M, smc=True,  twisted=True,  ess_min_percent=ess_min_percent, alpha=alpha),
        ]
        batch_metrics = [compute_metrics_for_cfg(dataset_test, batch, **c) for c in cfgs]
        for k in results.keys():
            results[k].append([m[k] for m in batch_metrics])  # shape per key: [num_batches, 6]

    # ----- Summaries (mean, std, se) -----
    def summarize(arr_2d):
        t = torch.tensor(arr_2d)  # [num_batches, 6]
        n = t.shape[0]
        mean = t.mean(dim=0)
        # Use unbiased sample std for SE; handle n<2
        std = t.std(dim=0, unbiased=True) if n > 1 else torch.zeros_like(mean)
        se = std / (n ** 0.5) if n > 0 else torch.zeros_like(mean)
        return mean.tolist(), std.tolist(), se.tolist(), int(n)

    nll_mean, nll_std, nll_se, n_batches = summarize(results["nll"])
    tv_mean,  tv_std,  tv_se,  _        = summarize(results["tv"])
    b_mean,   b_std,   b_se,   _        = summarize(results["brier"])

    # ----- Print CSV tables -----
    print("Time-Weighted NLL")
    print("Metric,Mean,Std Dev,SE,N")
    for i,lbl in enumerate(labels):
        print(f"{lbl},{nll_mean[i]},{nll_std[i]},{nll_se[i]},{n_batches}")

    print("\nTime-Weighted Brier Score")
    print("Metric,Mean,Std Dev,SE,N")
    for i,lbl in enumerate(labels):
        print(f"{lbl},{b_mean[i]},{b_std[i]},{b_se[i]},{n_batches}")

    print("\nTime-Weighted TV Error (1 - p_true)")
    print("Metric,Mean,Std Dev,SE,N")
    for i,lbl in enumerate(labels):
        print(f"{lbl},{tv_mean[i]},{tv_std[i]},{tv_se[i]},{n_batches}")

    # ----- Build tidy DataFrame -----
    rows = []
    for i, lbl in enumerate(labels):
        rows += [
            {"metric": "nll",   "config": lbl, "mean": nll_mean[i], "std": nll_std[i], "se": nll_se[i], "n": n_batches},
            {"metric": "brier", "config": lbl, "mean": b_mean[i],   "std": b_std[i],   "se": b_se[i],   "n": n_batches},
            {"metric": "tv",    "config": lbl, "mean": tv_mean[i],  "std": tv_std[i],  "se": tv_se[i],  "n": n_batches},
        ]
    df = pd.DataFrame(rows, columns=["metric","config","mean","std","se","n"])

    return df, results

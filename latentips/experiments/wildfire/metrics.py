from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
from einops import rearrange
from tqdm import tqdm
import pandas as pd

from .data import create_wildfire_dataloader
from .models import TwistNet, WFModel, BernoulliDecoderConstantP, InitEncoder, ScoreNet
from .defaults import WILDFIRE_DEFAULTS
from latentips.experiments.wildfire.utils import FireMask
from latentips.core.latent_ips import LatentIPS


@torch.no_grad()
def _sample_posterior(model: LatentIPS, context: dict, dt: float, particles: int, alpha: float, twisted: bool) -> torch.Tensor:
    out = model.sample_trajectory(
        context,
        dt=dt,
        q_type="inf_optimal",
        return_sample=True,
        alpha=alpha,
        smc=True,
        M=particles,
        twisted=twisted,
    )
    states = out[0]
    b = context["obs_states"].shape[0]
    states = rearrange(states, "t (b m) h w s -> t b m h w s", b=b, m=particles)
    return states


@torch.no_grad()
def _sample_prior(model: LatentIPS, context: dict, dt: float, particles: int) -> torch.Tensor:
    out = model.sample_trajectory(
        context,
        dt=dt,
        q_type="prior_encode_first",
        return_sample=True,
        alpha=1.0,
        smc=False,
        M=particles,
    )
    states = out[0]
    b = context["obs_states"].shape[0]
    states = rearrange(states, "t (b m) h w s -> t b m h w s", b=b, m=particles)
    return states


def _bce_per_sample_from_particles(states: torch.Tensor, context: dict, max_days: int, steps_per_day: int) -> torch.Tensor:
    criterion = nn.BCELoss(reduction="none")
    targets = context["obs_states"].float()
    b, days, _, _ = targets.shape
    assert days == max_days

    losses = torch.zeros(b)
    for day in range(max_days):
        t_idx = day * steps_per_day
        discrete = states[t_idx].argmax(dim=-1)
        burning_prob = (discrete == 1).float().mean(dim=1)
        day_losses = criterion(burning_prob, targets[:, day]).mean(dim=[1, 2])
        losses += day_losses
    return losses / max_days


def _build_model(device: str, nas: bool, cfg: dict) -> LatentIPS:
    s = cfg["S"]
    d = cfg["d"]
    t_max = cfg["t_max"]

    class WFModelInitial(nn.Module):
        def __init__(self, wfmodel, init_logits):
            super().__init__()
            self.wfmodel = wfmodel
            self.init_logits = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))
            self.wfmodel.init_net.out_conv.conv.conv[-1].bias = self.init_logits

        def forward(self, context):
            return self.wfmodel.get_unnorm_x_given_z0(context)

    log_out_rates_model = WFModel(S=s)
    twist_model = ScoreNet(S=s) if nas else TwistNet(S=s, d=d)
    emission = BernoulliDecoderConstantP(init_on=0.99)
    init_encoder = InitEncoder(S=s)
    initial_dist = WFModelInitial(log_out_rates_model, [0.0, -3.0])

    model = LatentIPS(
        s=s,
        log_out_rates_model=log_out_rates_model,
        twist_model=twist_model,
        initial_dist=initial_dist,
        emission_model=emission,
        t_max=t_max,
        lag_len=1,
        full_context=True,
        init_encoder=init_encoder,
    ).to(device)

    model.log_out_rates_model_lagged = deepcopy(model.log_out_rates_model)
    model.initial_dist_lagged = deepcopy(model.initial_dist)
    model.eval()
    return model


def evaluate_model_paths(
    model_paths: list[str],
    device: str,
    train_dir: str | None = None,
    test_dir: str | None = None,
    out_dir: str | Path = ".",
    cfg: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = dict(WILDFIRE_DEFAULTS if cfg is None else cfg)
    eval_cfg = cfg["evaluation"]

    train_dir = train_dir or cfg["train_dir"]
    test_dir = test_dir or cfg["test_dir"]

    dt = eval_cfg["dt"]
    max_days = cfg["max_days"]
    steps_per_day = int(round(1.0 / dt))
    particles = eval_cfg["M_particles"]
    alpha_grid = eval_cfg["alpha_grid"]

    train_loader = create_wildfire_dataloader(
        data_dir=train_dir,
        batch_size=eval_cfg["train_batch_size"],
        max_days=max_days,
        size=cfg["img_size"],
        shuffle=True,
    )
    test_loader = create_wildfire_dataloader(
        data_dir=test_dir,
        batch_size=eval_cfg["test_batch_size"],
        max_days=max_days,
        size=cfg["img_size"],
        shuffle=False,
    )

    train_subset = []
    for batch in train_loader:
        train_subset.append(batch)
        if len(train_subset) >= 3:
            break

    summary_rows = []
    alpha_rows = []

    mask = FireMask()

    for mp in model_paths:
        mp = Path(mp)
        name = mp.name.lower()
        nas = "nas" in name
        twisted = not ("nasmc" in name)

        model = _build_model(device=device, nas=nas, cfg=cfg)
        state = torch.load(str(mp), map_location=device)
        model.load_state_dict(state)

        best_alpha = None
        best_score = float("inf")

        for alpha in alpha_grid:
            sample_losses = []
            for batch in train_subset:
                context = {k: v.to(device) for k, v in batch.items()}
                context["mask"] = mask
                states = _sample_posterior(model, context, dt=dt, particles=particles, alpha=alpha, twisted=twisted)
                sample_losses.append(_bce_per_sample_from_particles(states.cpu(), {k: v.cpu() for k, v in context.items()}, max_days=max_days, steps_per_day=steps_per_day))

            all_losses = torch.cat(sample_losses)
            mean = all_losses.mean().item()
            std = all_losses.std().item()
            alpha_rows.append({
                "model": str(mp),
                "alpha": alpha,
                "train_3batch_posterior_bce": mean,
                "train_3batch_posterior_bce_std": std,
            })
            if mean < best_score:
                best_score = mean
                best_alpha = alpha

        test_post_losses = []
        test_prior_losses = []
        for batch in tqdm(test_loader, desc=f"Eval {mp.name}", leave=False):
            context = {k: v.to(device) for k, v in batch.items()}
            context["mask"] = mask
            post_states = _sample_posterior(model, context, dt=dt, particles=particles, alpha=best_alpha, twisted=twisted)
            prior_states = _sample_prior(model, context, dt=dt, particles=particles)
            cpu_ctx = {k: v.cpu() for k, v in context.items()}
            test_post_losses.append(_bce_per_sample_from_particles(post_states.cpu(), cpu_ctx, max_days=max_days, steps_per_day=steps_per_day))
            test_prior_losses.append(_bce_per_sample_from_particles(prior_states.cpu(), cpu_ctx, max_days=max_days, steps_per_day=steps_per_day))

        post = torch.cat(test_post_losses)
        prior = torch.cat(test_prior_losses)
        summary_rows.append({
            "model": str(mp),
            "best_alpha": best_alpha,
            "train_3batch_posterior_bce_at_best": best_score,
            "test_posterior_bce": post.mean().item(),
            "test_posterior_bce_std": post.std().item(),
            "test_prior_bce": prior.mean().item(),
            "test_prior_bce_std": prior.std().item(),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_alphas = pd.DataFrame(alpha_rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(out_dir / "eval_summary.csv", index=False)
    df_alphas.to_csv(out_dir / "eval_alphas.csv", index=False)
    return df_summary, df_alphas

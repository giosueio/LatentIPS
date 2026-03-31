#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from latentips.core.latent_ips import LatentIPS
from latentips.core.training import psi_sleep_train_step, wake_train_step_no_w
from latentips.experiments.sirs.data import SIRIPS
from latentips.experiments.sirs.models import (
    InitialDistribution,
    BernoulliDecoder,
    SIRModel,
    TwistModel,
    SIRTwistNet,
)
from latentips.experiments.sirs.defaults import (
    SIRS_METHOD_DEFAULTS,
    SIRS_INFERENCE_DEFAULTS,
    SIRS_PARAM_DEFAULTS,
)
from latentips.experiments.wildfire.data import create_wildfire_dataloader
from latentips.experiments.wildfire.models import (
    TwistNet,
    ScoreNet,
    WFModel,
    BernoulliDecoderConstantP,
    InitEncoder,
)
from latentips.experiments.wildfire.defaults import WILDFIRE_DEFAULTS, WILDFIRE_METHOD_DEFAULTS
from latentips.experiments.wildfire.utils import FireMask
from latentips.utils.logging import save_checkpoint, build_run_metadata, set_deterministic, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LatentIPS canonical training entrypoint")
    p.add_argument("--experiment", choices=["sirs_inference", "sirs_param", "wildfire"], required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", default="outputs")
    return p.parse_args()


def _sirs_hidden(cfg: dict) -> tuple[dict, dict]:
    hd = cfg["hidden_dims"]
    hmd = cfg["hidden_mlp_dims"]
    return hd, hmd


def _build_sirs_twist(method: str, n_future_obs: int, hidden_dims: dict, hidden_mlp_dims: dict, n_layers: int, device: str):
    if method in {"twistnet_kl", "twistnet_dre"}:
        return SIRTwistNet(
            s=3,
            n_future_obs=n_future_obs,
            cov_dim=16,
            hidden_dims=hidden_dims,
            hidden_mlp_dims=hidden_mlp_dims,
            n_layers=n_layers,
        ).to(device)
    if method == "tag_dre":
        return TwistModel(
            n_future_obs=n_future_obs,
            s=3,
            cov_dim=16,
            hidden_dims=hidden_dims,
            hidden_mlp_dims=hidden_mlp_dims,
            n_layers=n_layers,
            tag=True,
        ).to(device)
    return TwistModel(
        n_future_obs=n_future_obs,
        s=3,
        cov_dim=16,
        hidden_dims=hidden_dims,
        hidden_mlp_dims=hidden_mlp_dims,
        n_layers=n_layers,
    ).to(device)


def _build_sirs_model(method: str, cfg: dict, device: str, params_init: tuple[float, float, float, float], p: float) -> LatentIPS:
    hidden_dims, hidden_mlp_dims = _sirs_hidden(cfg)
    twist_model = _build_sirs_twist(
        method=method,
        n_future_obs=cfg["n_future_obs"],
        hidden_dims=hidden_dims,
        hidden_mlp_dims=hidden_mlp_dims,
        n_layers=cfg["n_layers"],
        device=device,
    )

    log_out_rates_model = SIRModel(params_init).to(device)
    initial_dist = InitialDistribution(s=3).to(device)
    l_init = torch.logit(torch.tensor(p))
    decoder = BernoulliDecoder(l_init=l_init, log_delta=np.log(1e-8)).to(device)

    model = LatentIPS(
        s=3,
        log_out_rates_model=log_out_rates_model,
        initial_dist=initial_dist,
        twist_model=twist_model,
        emission_model=decoder,
        t_max=cfg["T"],
        lag_len=cfg["n_future_obs"],
        future_mask_value=5,
    ).to(device)

    init_probs = torch.tensor([0.9, 0.1, 0.0], device=device)
    init_logits = torch.log(init_probs + 1e-10)
    model.initial_dist.logit_p0 = torch.nn.Parameter(init_logits)

    model.log_out_rates_model_lagged = deepcopy(model.log_out_rates_model)
    model.initial_dist_lagged = deepcopy(model.initial_dist)
    return model


def run_sirs_param(method: str, device: str, output_dir: Path) -> None:
    if method not in SIRS_METHOD_DEFAULTS:
        raise ValueError(f"Unknown SIRS method: {method}")

    method_cfg = SIRS_METHOD_DEFAULTS[method]
    cfg = dict(SIRS_PARAM_DEFAULTS)
    set_deterministic(cfg["seed"])

    params_true = cfg["params_true"]
    params_init = cfg["params_init"]
    p = cfg["p"]

    dataset = SIRIPS(
        N=cfg["N"],
        T=cfg["T"],
        n_nodes=cfg["n_nodes"],
        K=cfg["K"],
        params=params_true,
        noise_type="bernoulli",
        p=p,
    )
    dataset.simulate()
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    model = _build_sirs_model(method=method, cfg=cfg, device=device, params_init=params_init, p=p)

    custom_mask = torch.tensor([[1, 1, 0], [0, 1, 1], [1, 0, 1]], device=device).float()

    out = output_dir / "sirs_param" / method
    out.mkdir(parents=True, exist_ok=True)

    rpe, alpha0s, alpha1s, betas, gammas = [], [], [], [], []

    if method != "bpf":
        pre_cfg = cfg["pretrain"]
        psi_optimizer_pre = torch.optim.Adam(model.twist_model.parameters(), lr=pre_cfg["lr_psi"])
        for _ in tqdm(range(pre_cfg["steps"]), desc=f"SIRS pretrain [{method}]"):
            batch = next(iter(train_loader))
            context = {k: v.to(device) for k, v in batch.items()}
            context["mask"] = custom_mask
            psi_sleep_train_step(
                model,
                psi_optimizer_pre,
                context,
                pre_cfg["dt"],
                pre_cfg["M"],
                pre_cfg["n_steps_per_trajectory"],
                loss_type=method_cfg["loss_type"],
                wandb_log=None,
            )

    ws_cfg = cfg["wake_sleep"]
    theta_params = list(model.log_out_rates_model.parameters()) + list(model.initial_dist.parameters())
    theta_optimizer = torch.optim.Adam(theta_params, lr=ws_cfg["lr_theta"])

    if method != "bpf":
        psi_optimizer = torch.optim.Adam(model.twist_model.parameters(), lr=ws_cfg["lr_psi"])

    for _ in tqdm(range(ws_cfg["global_steps"]), desc=f"SIRS wake/sleep [{method}]"):
        for _ in range(ws_cfg["inner_steps"]):
            batch = next(iter(train_loader))
            context = {k: v.to(device) for k, v in batch.items()}
            context["mask"] = custom_mask

            wake_train_step_no_w(
                hipm=model,
                theta_optimizer=theta_optimizer,
                context=context,
                dt=ws_cfg["dt"],
                M=ws_cfg["M"],
                wandb_log=None,
                n_steps_per_trajectory=ws_cfg["n_steps_per_trajectory"],
                approx_type="full",
                alpha=1.0,
                smc=method_cfg["smc"],
                twisted=method_cfg["twisted"],
                q_type="prior" if method == "bpf" else "inf_optimal",
            )

            alpha0 = model.log_out_rates_model.log_alpha0.exp().item()
            alpha1 = model.log_out_rates_model.log_alpha1.exp().item()
            beta = model.log_out_rates_model.log_beta.exp().item()
            gamma = model.log_out_rates_model.log_gamma.exp().item()

            rel_param_error = (
                abs(alpha0 - params_true[0]) / params_true[0]
                + abs(alpha1 - params_true[1]) / params_true[1]
                + abs(beta - params_true[2]) / params_true[2]
                + abs(gamma - params_true[3]) / params_true[3]
            )

            rpe.append(rel_param_error)
            alpha0s.append(alpha0)
            alpha1s.append(alpha1)
            betas.append(beta)
            gammas.append(gamma)

        if method != "bpf":
            for _ in range(ws_cfg["inner_steps"]):
                batch = next(iter(train_loader))
                context = {k: v.to(device) for k, v in batch.items()}
                context["mask"] = custom_mask
                psi_sleep_train_step(
                    model,
                    psi_optimizer,
                    context,
                    ws_cfg["dt"],
                    ws_cfg["M"],
                    ws_cfg["n_steps_per_trajectory"],
                    loss_type=method_cfg["loss_type"],
                    wandb_log=None,
                )

        model.log_out_rates_model_lagged = deepcopy(model.log_out_rates_model)
        model.initial_dist_lagged = deepcopy(model.initial_dist)

    np.savez(
        out / "arrays.npz",
        rpe=np.array(rpe, dtype=np.float64),
        alpha0s=np.array(alpha0s, dtype=np.float64),
        alpha1s=np.array(alpha1s, dtype=np.float64),
        betas=np.array(betas, dtype=np.float64),
        gammas=np.array(gammas, dtype=np.float64),
    )
    save_checkpoint(out / "final_model.pt", model.state_dict())

    meta = build_run_metadata(seed=cfg["seed"], defaults_version="sirs_param_v1")
    meta.update({"experiment": "sirs_param", "method": method, "defaults": cfg, "method_defaults": method_cfg})
    write_json(out / "run_metadata.json", meta)


def run_sirs_inference(method: str, device: str, output_dir: Path) -> None:
    if method not in SIRS_METHOD_DEFAULTS:
        raise ValueError(f"Unknown SIRS method: {method}")

    method_cfg = SIRS_METHOD_DEFAULTS[method]
    cfg = dict(SIRS_INFERENCE_DEFAULTS)
    set_deterministic(cfg["seed"])

    params_true = cfg["params_true"]
    p = cfg["p"]
    custom_mask = torch.tensor([[1, 1, 0], [0, 1, 1], [1, 0, 1]], device=device).float()

    out = output_dir / "sirs_inference" / method
    ds_dir = out / "datasets"
    ckpt_dir = out / "models"
    ds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for n_nodes in cfg["node_list"]:
        ds_path = ds_dir / f"sirips_n{n_nodes}.pt"
        if ds_path.exists():
            dataset = torch.load(ds_path)
        else:
            dataset = SIRIPS(
                N=cfg["N"],
                T=cfg["T"],
                n_nodes=n_nodes,
                K=cfg["K"],
                params=params_true,
                noise_type="bernoulli",
                p=p,
            )
            dataset.simulate()
            torch.save(dataset, ds_path)

        model = _build_sirs_model(method=method, cfg=cfg, device=device, params_init=params_true, p=p)

        if method != "bpf":
            pre_cfg = cfg["pretrain"]
            train_loader = torch.utils.data.DataLoader(dataset, batch_size=pre_cfg["batch_size"], shuffle=True)
            psi_optimizer = torch.optim.Adam(model.twist_model.parameters(), lr=pre_cfg["lr_psi"])

            for _ in tqdm(range(pre_cfg["steps"]), desc=f"SIRS inference pretrain n={n_nodes} [{method}]"):
                batch = next(iter(train_loader))
                context = {k: v.to(device) for k, v in batch.items()}
                context["mask"] = custom_mask
                psi_sleep_train_step(
                    model,
                    psi_optimizer,
                    context,
                    pre_cfg["dt"],
                    pre_cfg["M"],
                    pre_cfg["n_steps_per_trajectory"],
                    loss_type=method_cfg["loss_type"],
                    wandb_log=None,
                )

        save_checkpoint(ckpt_dir / f"model_n{n_nodes}.pt", model.state_dict())

    meta = build_run_metadata(seed=cfg["seed"], defaults_version="sirs_inference_v1")
    meta.update({"experiment": "sirs_inference", "method": method, "defaults": cfg, "method_defaults": method_cfg})
    write_json(out / "run_metadata.json", meta)


def _build_wildfire_model(method: str, cfg: dict, device: str) -> LatentIPS:
    method_cfg = WILDFIRE_METHOD_DEFAULTS[method]
    s = cfg["S"]

    class WFModelInitial(torch.nn.Module):
        def __init__(self, wfmodel, init_logits):
            super().__init__()
            self.wfmodel = wfmodel
            self.init_logits = torch.nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))
            self.wfmodel.init_net.out_conv.conv.conv[-1].bias = self.init_logits

        def forward(self, context):
            return self.wfmodel.get_unnorm_x_given_z0(context)

    log_out_rates_model = WFModel(S=s)
    if method_cfg["model_type"] == "score_net":
        twist_model = ScoreNet(S=s)
    else:
        twist_model = TwistNet(S=s, d=cfg["d"])

    model = LatentIPS(
        s=s,
        log_out_rates_model=log_out_rates_model,
        twist_model=twist_model,
        initial_dist=WFModelInitial(log_out_rates_model, [0.0, -3.0]),
        emission_model=BernoulliDecoderConstantP(init_on=0.99),
        t_max=cfg["t_max"],
        lag_len=1,
        full_context=True,
        init_encoder=InitEncoder(S=s),
    ).to(device)

    model.log_out_rates_model_lagged = deepcopy(model.log_out_rates_model)
    model.initial_dist_lagged = deepcopy(model.initial_dist)
    return model


def _set_requires_grad(module: torch.nn.Module, requires_grad: bool) -> None:
    for p in module.parameters():
        p.requires_grad = requires_grad


def run_wildfire(method: str, device: str, output_dir: Path) -> None:
    if method not in WILDFIRE_METHOD_DEFAULTS:
        raise ValueError(f"Unknown wildfire method: {method}")

    method_cfg = WILDFIRE_METHOD_DEFAULTS[method]
    cfg = dict(WILDFIRE_DEFAULTS)
    set_deterministic(cfg["seed"])

    out = output_dir / "wildfire" / method
    out.mkdir(parents=True, exist_ok=True)

    pre_cfg = cfg["pretrain"]
    ws_cfg = cfg["wake_sleep"]

    train_loader_pre = create_wildfire_dataloader(
        data_dir=cfg["train_dir"],
        batch_size=pre_cfg["batch_size"],
        max_days=cfg["max_days"],
        size=cfg["img_size"],
        shuffle=True,
    )

    model = _build_wildfire_model(method=method, cfg=cfg, device=device)
    custom_mask = FireMask()

    psi = list(model.twist_model.parameters()) + list(model.init_encoder.parameters())
    psi_optimizer_pre = torch.optim.Adam(psi, lr=pre_cfg["lr_psi"])

    _set_requires_grad(model.log_out_rates_model, False)
    _set_requires_grad(model.emission_model, False)
    _set_requires_grad(model.initial_dist, False)
    _set_requires_grad(model.twist_model, True)

    for _ in tqdm(range(pre_cfg["steps"]), desc=f"Wildfire pretrain [{method}]"):
        batch = next(iter(train_loader_pre))
        context = {k: v.to(device) for k, v in batch.items()}
        context["mask"] = custom_mask
        dt = float(np.random.choice(pre_cfg["dt_values"]))
        psi_sleep_train_step(
            model,
            psi_optimizer_pre,
            context,
            dt,
            pre_cfg["M"],
            pre_cfg["n_steps_per_trajectory"],
            loss_type=method_cfg["loss_type"],
            wandb_log=None,
            grad_clip_value=1.0,
        )

    save_checkpoint(out / "pretrain.pt", model.state_dict())

    train_loader = create_wildfire_dataloader(
        data_dir=cfg["train_dir"],
        batch_size=ws_cfg["batch_size"],
        max_days=cfg["max_days"],
        size=cfg["img_size"],
        shuffle=True,
    )

    theta = list(model.log_out_rates_model.parameters()) + list(model.initial_dist.parameters()) + list(model.emission_model.parameters())
    theta_optimizer = torch.optim.Adam(theta, lr=ws_cfg["theta_lr"])
    psi_optimizer = torch.optim.Adam(psi, lr=ws_cfg["psi_lr"])

    for step in tqdm(range(ws_cfg["global_steps"]), desc=f"Wildfire wake/sleep [{method}]"):
        for _ in range(ws_cfg["theta_steps"]):
            batch = next(iter(train_loader))
            context = {k: v.to(device) for k, v in batch.items()}
            context["mask"] = custom_mask
            _set_requires_grad(model.log_out_rates_model, True)
            _set_requires_grad(model.emission_model, True)
            _set_requires_grad(model.initial_dist, True)
            _set_requires_grad(model.twist_model, False)
            dt = float(np.random.choice(ws_cfg["dt_values"]))
            wake_train_step_no_w(
                hipm=model,
                theta_optimizer=theta_optimizer,
                context=context,
                dt=dt,
                M=ws_cfg["M"],
                wandb_log=None,
                n_steps_per_trajectory=ws_cfg["theta_n_steps_per_trajectory"],
                approx_type="mc",
                alpha=1.0,
                smc=method_cfg["smc"],
                twisted=method_cfg["twisted"],
                q_type="inf_optimal",
            )

        for _ in range(ws_cfg["phi_steps"]):
            batch = next(iter(train_loader))
            context = {k: v.to(device) for k, v in batch.items()}
            context["mask"] = custom_mask
            _set_requires_grad(model.log_out_rates_model, False)
            _set_requires_grad(model.emission_model, False)
            _set_requires_grad(model.initial_dist, False)
            _set_requires_grad(model.twist_model, True)
            dt = float(np.random.choice(ws_cfg["dt_values"]))
            psi_sleep_train_step(
                model,
                psi_optimizer,
                context,
                dt,
                M=1,
                n_steps_per_trajectory=ws_cfg["phi_n_steps_per_trajectory"],
                loss_type=method_cfg["loss_type"],
                wandb_log=None,
                grad_clip_value=1.0,
            )

        model.log_out_rates_model_lagged = deepcopy(model.log_out_rates_model)
        model.initial_dist_lagged = deepcopy(model.initial_dist)
        save_checkpoint(out / f"checkpoint_step{step}.pt", model.state_dict())

    save_checkpoint(out / "final_model.pt", model.state_dict())

    meta = build_run_metadata(seed=cfg["seed"], defaults_version="wildfire_v1")
    meta.update({"experiment": "wildfire", "method": method, "defaults": cfg, "method_defaults": method_cfg})
    write_json(out / "run_metadata.json", meta)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    start = time.time()
    if args.experiment == "sirs_param":
        run_sirs_param(method=args.method, device=args.device, output_dir=output_dir)
    elif args.experiment == "sirs_inference":
        run_sirs_inference(method=args.method, device=args.device, output_dir=output_dir)
    elif args.experiment == "wildfire":
        run_wildfire(method=args.method, device=args.device, output_dir=output_dir)
    else:
        raise ValueError(f"Unsupported experiment: {args.experiment}")

    print(f"Completed in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from latentips.core.latent_ips import LatentIPS
from latentips.experiments.sirs.data import SIRIPS
from latentips.experiments.sirs.metrics import traj_prob_metrics_table_batched
from latentips.experiments.sirs.models import (
    BernoulliDecoder,
    InitialDistribution,
    SIRModel,
    SIRTwistNet,
    TwistModel,
)
from latentips.experiments.sirs.defaults import (
    SIRS_INFERENCE_DEFAULTS,
    SIRS_METHOD_DEFAULTS,
    SIRS_PARAM_DEFAULTS,
)
from latentips.experiments.wildfire.defaults import WILDFIRE_DEFAULTS, WILDFIRE_METHOD_DEFAULTS
from latentips.experiments.wildfire.metrics import evaluate_model_paths
from latentips.utils.logging import load_checkpoint, build_run_metadata, set_deterministic, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LatentIPS canonical evaluation entrypoint")
    p.add_argument("--experiment", choices=["sirs_inference", "sirs_param", "wildfire"], required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--input-dir", default="outputs", help="Directory containing train.py artifacts")
    p.add_argument("--output-dir", default="outputs", help="Directory for evaluation outputs")
    return p.parse_args()


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _sirs_hidden(cfg: dict) -> tuple[dict, dict]:
    return cfg["hidden_dims"], cfg["hidden_mlp_dims"]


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


def _make_sirs_mask(device: str) -> torch.Tensor:
    return torch.tensor([[1, 1, 0], [0, 1, 1], [1, 0, 1]], device=device).float()


def evaluate_sirs_inference(method: str, device: str, input_dir: Path, output_dir: Path) -> None:
    if method not in SIRS_METHOD_DEFAULTS:
        raise ValueError(f"Unknown SIRS method: {method}")

    cfg = dict(SIRS_INFERENCE_DEFAULTS)
    set_deterministic(cfg["seed"])

    run_dir = input_dir / "sirs_inference" / method
    ds_dir = run_dir / "datasets"
    ckpt_dir = run_dir / "models"

    eval_cfg = cfg["eval"]
    custom_mask = _make_sirs_mask(device)

    rows = []
    missing = []

    for n_nodes in cfg["node_list"]:
        ds_path = ds_dir / f"sirips_n{n_nodes}.pt"
        ckpt_path = ckpt_dir / f"model_n{n_nodes}.pt"
        if not ds_path.exists() or not ckpt_path.exists():
            missing.append({"n_nodes": n_nodes, "dataset": str(ds_path), "checkpoint": str(ckpt_path)})
            continue

        dataset_test = _torch_load(ds_path)
        if not isinstance(dataset_test, SIRIPS):
            raise TypeError(f"Unexpected dataset type for {ds_path}: {type(dataset_test)}")

        test_loader = torch.utils.data.DataLoader(dataset_test, batch_size=eval_cfg["batch_size"], shuffle=False)
        model = _build_sirs_model(method=method, cfg=cfg, device=device, params_init=cfg["params_true"], p=cfg["p"])

        state = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(state)
        model.eval()

        table, _ = traj_prob_metrics_table_batched(
            device=device,
            model=model,
            dataset_test=dataset_test,
            test_loader=test_loader,
            custom_mask=custom_mask,
            dt=eval_cfg["dt"],
            M=eval_cfg["M"],
            ess_min_percent=eval_cfg["ess_min_percent"],
            alpha=eval_cfg["alpha"],
        )
        table = table.copy()
        table["n_nodes"] = n_nodes
        rows.append(table)

    out = output_dir / "sirs_inference" / method
    out.mkdir(parents=True, exist_ok=True)

    if rows:
        result = pd.concat(rows, ignore_index=True)
        result.to_csv(out / "metrics.csv", index=False)
    else:
        result = pd.DataFrame(columns=["metric", "config", "mean", "std", "se", "n", "n_nodes"])
        result.to_csv(out / "metrics.csv", index=False)

    payload = {
        "missing_artifacts": missing,
        "evaluated_nodes": sorted({int(v) for v in result.get("n_nodes", pd.Series(dtype=int)).tolist()}) if not result.empty else [],
    }
    with open(out / "notes.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    meta = build_run_metadata(seed=cfg["seed"], defaults_version="sirs_inference_v1")
    meta.update({"experiment": "sirs_inference", "method": method, "defaults": cfg})
    write_json(out / "run_metadata.json", meta)


def evaluate_sirs_param(method: str, input_dir: Path, output_dir: Path) -> None:
    if method not in SIRS_METHOD_DEFAULTS:
        raise ValueError(f"Unknown SIRS method: {method}")

    cfg = dict(SIRS_PARAM_DEFAULTS)
    set_deterministic(cfg["seed"])

    run_dir = input_dir / "sirs_param" / method
    arrays_path = run_dir / "arrays.npz"
    if not arrays_path.exists():
        raise FileNotFoundError(f"Missing SIRS parameter arrays: {arrays_path}")

    arrays = dict(**{k: v for k, v in np.load(arrays_path).items()})
    summary = {
        "final_rpe": float(arrays["rpe"][-1]),
        "min_rpe": float(arrays["rpe"].min()),
        "final_alpha0": float(arrays["alpha0s"][-1]),
        "final_alpha1": float(arrays["alpha1s"][-1]),
        "final_beta": float(arrays["betas"][-1]),
        "final_gamma": float(arrays["gammas"][-1]),
        "num_updates": int(arrays["rpe"].shape[0]),
    }

    out = output_dir / "sirs_param" / method
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)

    pd.DataFrame(
        {
            "step": list(range(arrays["rpe"].shape[0])),
            "rpe": arrays["rpe"],
            "alpha0": arrays["alpha0s"],
            "alpha1": arrays["alpha1s"],
            "beta": arrays["betas"],
            "gamma": arrays["gammas"],
        }
    ).to_csv(out / "trajectory.csv", index=False)

    meta = build_run_metadata(seed=cfg["seed"], defaults_version="sirs_param_v1")
    meta.update({"experiment": "sirs_param", "method": method, "defaults": cfg})
    write_json(out / "run_metadata.json", meta)


def _pick_wildfire_checkpoint(run_dir: Path) -> Path:
    final_ckpt = run_dir / "final_model.pt"
    if final_ckpt.exists():
        return final_ckpt

    step_ckpts = sorted(run_dir.glob("checkpoint_step*.pt"), key=lambda p: int(p.stem.replace("checkpoint_step", "")))
    if step_ckpts:
        return step_ckpts[-1]

    raise FileNotFoundError(f"No wildfire checkpoints found in {run_dir}")


def evaluate_wildfire(method: str, device: str, input_dir: Path, output_dir: Path) -> None:
    if method not in WILDFIRE_METHOD_DEFAULTS:
        raise ValueError(f"Unknown wildfire method: {method}")

    cfg = dict(WILDFIRE_DEFAULTS)
    set_deterministic(cfg["seed"])

    run_dir = input_dir / "wildfire" / method
    ckpt = _pick_wildfire_checkpoint(run_dir)

    out = output_dir / "wildfire" / method
    out.mkdir(parents=True, exist_ok=True)

    evaluate_model_paths(
        model_paths=[str(ckpt)],
        device=device,
        train_dir=cfg["train_dir"],
        test_dir=cfg["test_dir"],
        out_dir=out,
        cfg=cfg,
    )

    meta = build_run_metadata(seed=cfg["seed"], defaults_version="wildfire_v1")
    meta.update({
        "experiment": "wildfire",
        "method": method,
        "defaults": cfg,
        "evaluated_checkpoint": str(ckpt),
    })
    write_json(out / "run_metadata.json", meta)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if args.experiment == "sirs_inference":
        evaluate_sirs_inference(method=args.method, device=args.device, input_dir=input_dir, output_dir=output_dir)
    elif args.experiment == "sirs_param":
        evaluate_sirs_param(method=args.method, input_dir=input_dir, output_dir=output_dir)
    elif args.experiment == "wildfire":
        evaluate_wildfire(method=args.method, device=args.device, input_dir=input_dir, output_dir=output_dir)
    else:
        raise ValueError(f"Unsupported experiment: {args.experiment}")


if __name__ == "__main__":
    main()

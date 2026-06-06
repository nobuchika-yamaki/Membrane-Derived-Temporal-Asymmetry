#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_cell_agency_index_from_scratch.py

Fresh simulation + agency-index assay.

No old CSV search.
No external data.
No agency variable, no action command, no intention, no reproduction, no fitness, no self-model.

Pipeline:
    fixed 10-hole release state
    passive open-sea environments
    observed passive motion -> later structural consequence
    A_cell(t) = |epsilon_slow(t)| - |epsilon_fast(t)|

The motor-command analogue is the observed passive movement of components/aggregate.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


ENVIRONMENTS = [
    "homogeneous",
    "patchy_resource",
    "flow_diverse",
    "shear_diverse",
    "residence_diverse",
    "mixed_niche",
]


# ---------------------------------------------------------------------
# Config / logging
# ---------------------------------------------------------------------

def make_config(mode: str, seed: int) -> Dict:
    if mode == "smoke":
        return dict(
            mode=mode,
            seed=seed,
            n_holes=10,
            formation_steps=300,
            open_steps=550,
            sample_interval=5,
            dt=0.035,
            max_delay=14,
            fast_delay_max=3,
            cv_folds=5,
            ridge_lambda=1e-3,
            null_permutations=50,
            cluster_distance=0.145,
            initial_ring_radius=0.24,
            surface_tension=0.034,
            brownian=0.0035,
        )
    if mode == "main":
        return dict(
            mode=mode,
            seed=seed,
            n_holes=10,
            formation_steps=1200,
            open_steps=1800,
            sample_interval=5,
            dt=0.035,
            max_delay=22,
            fast_delay_max=4,
            cv_folds=5,
            ridge_lambda=1e-3,
            null_permutations=160,
            cluster_distance=0.145,
            initial_ring_radius=0.24,
            surface_tension=0.034,
            brownian=0.0035,
        )
    raise ValueError(mode)


class Logger:
    def __init__(self, outdir: Path):
        self.t0 = time.time()
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.fp = open(self.outdir / "00_run.log", "w", encoding="utf-8")

    def log(self, msg: str):
        line = f"[{time.time()-self.t0:9.1f}s] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self):
        self.fp.close()


# ---------------------------------------------------------------------
# Passive cell/protocell model
# ---------------------------------------------------------------------

def env_params(name: str) -> Dict:
    table = {
        "homogeneous":       dict(flow=0.016, shear=0.010, patch=0.00, residence=0.12, vortex=0.00, slow_gain=0.18, resource_base=0.25),
        "patchy_resource":   dict(flow=0.017, shear=0.012, patch=0.75, residence=0.16, vortex=0.00, slow_gain=0.24, resource_base=0.24),
        "flow_diverse":      dict(flow=0.052, shear=0.016, patch=0.22, residence=0.10, vortex=0.82, slow_gain=0.34, resource_base=0.22),
        "shear_diverse":     dict(flow=0.017, shear=0.082, patch=0.10, residence=0.08, vortex=0.24, slow_gain=0.68, resource_base=0.21),
        "residence_diverse": dict(flow=0.013, shear=0.011, patch=0.32, residence=0.82, vortex=0.05, slow_gain=0.54, resource_base=0.25),
        "mixed_niche":       dict(flow=0.038, shear=0.056, patch=0.58, residence=0.58, vortex=0.48, slow_gain=0.58, resource_base=0.24),
    }
    return table[name].copy()


def initial_state(cfg: Dict, rng: np.random.Generator) -> Dict:
    n = cfg["n_holes"]
    theta = np.linspace(0, 2*np.pi, n, endpoint=False)
    r = cfg["initial_ring_radius"]
    pos = np.vstack([
        0.5 + r*np.cos(theta),
        0.5 + r*np.sin(theta),
        0.5 + 0.055*np.sin(2*theta),
    ]).T
    pos += rng.normal(0, 0.010, size=pos.shape)
    return dict(
        pos=np.clip(pos, 0.06, 0.94),
        vel=rng.normal(0, 0.001, size=pos.shape),
        mass=rng.uniform(0.95, 1.05, size=n),
        B=rng.uniform(0.48, 0.56, size=n),
        T=rng.uniform(0.30, 0.38, size=n),
        M=rng.uniform(1.00, 1.16, size=n),
        load=np.zeros((192, n)),
    )


def resource_at(pos: np.ndarray, p: Dict, t: int) -> np.ndarray:
    val = np.full(len(pos), p["resource_base"])
    if p["patch"] <= 0:
        return val
    centers = np.array([
        [0.25, 0.30, 0.50],
        [0.74, 0.64, 0.48],
        [0.52, 0.80, 0.60],
    ])
    widths = np.array([0.13, 0.16, 0.12])
    for k, c in enumerate(centers):
        d2 = np.sum((pos - c)**2, axis=1)
        amp = p["patch"] * (0.30 + 0.07*np.sin(0.010*t + k))
        val += amp * np.exp(-d2/(2*widths[k]**2))
    return val


def residence_at(pos: np.ndarray, p: Dict, t: int) -> np.ndarray:
    c = np.array([0.50 + 0.08*np.sin(0.004*t), 0.50, 0.50])
    d2 = np.sum((pos - c)**2, axis=1)
    return p["residence"] * np.exp(-d2/(2*0.20**2))


def shear_at(pos: np.ndarray, p: Dict, t: int) -> np.ndarray:
    x = pos[:, 0]
    y = pos[:, 1]
    spatial = np.abs(np.sin(8*x + 0.013*t) * np.cos(7*y - 0.009*t))
    return p["shear"] * (0.55 + spatial)


def flow_at(pos: np.ndarray, p: Dict, t: int) -> np.ndarray:
    x = pos[:, 0] - 0.5
    y = pos[:, 1] - 0.5
    drift = np.zeros_like(pos)
    drift[:, 0] = p["flow"] * (0.38*np.sin(0.013*t) + 0.22)
    drift[:, 1] = p["flow"] * (0.34*np.cos(0.011*t))
    drift[:, 2] = p["flow"] * (0.14*np.sin(0.007*t))

    vortex = np.zeros_like(pos)
    vortex[:, 0] = -p["vortex"] * p["flow"] * y
    vortex[:, 1] =  p["vortex"] * p["flow"] * x
    vortex[:, 2] =  0.35*p["vortex"]*p["flow"]*np.sin(6*x + 0.010*t)

    sh = shear_at(pos, p, t)
    shear_vec = np.zeros_like(pos)
    shear_vec[:, 0] = sh * x
    shear_vec[:, 1] = -0.45 * sh * y
    shear_vec[:, 2] = 0.20 * sh * np.sin(5*(x+y))

    return drift + vortex + shear_vec


def passive_pair_forces(pos: np.ndarray, cfg: Dict, p: Dict) -> np.ndarray:
    n = len(pos)
    f = np.zeros_like(pos)
    center = pos.mean(axis=0)
    f += cfg["surface_tension"] * (1.0 + 0.50*p["residence"]) * (center - pos)

    for i in range(n):
        diff = pos - pos[i]
        dist = np.linalg.norm(diff, axis=1) + 1e-12
        mask = np.arange(n) != i

        close = (dist < 0.070) & mask
        if close.any():
            f[i] -= np.sum(diff[close]/dist[close, None] * (0.022*(0.070 - dist[close]))[:, None], axis=0)

        mid = (dist >= 0.070) & (dist < 0.30) & mask
        if mid.any():
            f[i] += np.sum(diff[mid]/dist[mid, None] * (0.0030*(dist[mid] - 0.070))[:, None], axis=0)

    return f


def cluster_labels(pos: np.ndarray, cfg: Dict) -> np.ndarray:
    n = len(pos)
    labels = -np.ones(n, dtype=int)
    cid = 0
    for i in range(n):
        if labels[i] >= 0:
            continue
        labels[i] = cid
        stack = [i]
        while stack:
            j = stack.pop()
            d = np.linalg.norm(pos - pos[j], axis=1)
            ns = np.where((d < cfg["cluster_distance"]) & (labels < 0))[0]
            for k in ns:
                labels[k] = cid
                stack.append(k)
        cid += 1
    return labels


def formation_phase(st: Dict, cfg: Dict, rng: np.random.Generator, logger: Logger):
    steps = cfg["formation_steps"]
    for t in range(steps):
        dt = cfg["dt"]
        st["B"] += dt * (0.12*(0.57 - st["B"]) + rng.normal(0, 0.0018, len(st["B"])))
        st["T"] += dt * (0.11*st["B"] - 0.045*st["T"])
        st["M"] += dt * (0.07*st["B"]*st["T"] - 0.028*(st["M"] - 1.0))
        st["B"] = np.clip(st["B"], 0.02, 1.80)
        st["T"] = np.clip(st["T"], 0.01, 1.50)
        st["M"] = np.clip(st["M"], 0.01, 4.00)
        if (t + 1) % max(1, steps//10) == 0:
            logger.log(f"  formation progress {t+1}/{steps}")


def open_step(st: Dict, cfg: Dict, p: Dict, rng: np.random.Generator, t: int):
    pos = st["pos"]
    dt = cfg["dt"]
    res = resource_at(pos, p, t)
    residence = residence_at(pos, p, t)
    sh = shear_at(pos, p, t)

    vel = (0.88 - 0.18*np.clip(residence, 0, 1))[:, None] * st["vel"]
    vel += flow_at(pos, p, t)
    vel += passive_pair_forces(pos, cfg, p)
    vel += rng.normal(0, cfg["brownian"], size=pos.shape) * (1.0 + 2.2*sh[:, None])

    pos2 = pos + dt*vel
    for d in range(3):
        hit = (pos2[:, d] < 0.04) | (pos2[:, d] > 0.96)
        vel[hit, d] *= -0.55
    pos2 = np.clip(pos2, 0.04, 0.96)

    speed = np.linalg.norm(vel, axis=1)
    load = np.roll(st["load"], 1, axis=0)
    load[0] = speed

    slow_lag = min(int(3 + round(6*p["slow_gain"])), load.shape[0]-1)
    fast_load = load[1]
    slow_load = load[slow_lag]

    slow_w = np.clip(0.12 + p["slow_gain"] + 2.0*np.mean(residence), 0.05, 1.35)
    fast_w = np.clip(0.88 - 0.45*p["slow_gain"] + 0.12*res, 0.05, 1.15)

    dB = dt * (
        0.088*res + 0.040*residence - 0.090*sh - 0.023*fast_load - 0.011*(st["B"] - 0.50)
    )
    dT = dt * (
        0.052*st["B"] + 0.018*st["M"] - 0.072*sh*fast_load
        + 0.052*fast_w*fast_load - 0.034*slow_w*slow_load - 0.018*(st["T"] - 0.33)
    )
    dM = dt * (
        0.050*st["B"]*st["T"] + 0.020*residence + 0.050*slow_w*slow_load
        - 0.020*sh - 0.030*(st["M"] - 1.0)
    )

    st["pos"] = pos2
    st["vel"] = vel
    st["load"] = load
    st["B"] = np.clip(st["B"] + dB + rng.normal(0, 0.0008, len(st["B"])), 0.02, 1.80)
    st["T"] = np.clip(st["T"] + dT + rng.normal(0, 0.0008, len(st["T"])), 0.01, 1.50)
    st["M"] = np.clip(st["M"] + dM + rng.normal(0, 0.0010, len(st["M"])), 0.01, 4.00)
    st["mass"] = np.clip(st["mass"] + dt*(0.010*res - 0.012*sh + 0.004*residence), 0.50, 2.20)


def feature_row(st: Dict, cfg: Dict, env: str, p: Dict, t: int) -> Dict:
    pos = st["pos"]
    mass = st["mass"]
    w = mass/(mass.sum() + 1e-12)
    cen = np.sum(pos*w[:, None], axis=0)
    centered = pos - cen
    cov = (centered*w[:, None]).T @ centered
    eig = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0))
    gyr = float(np.sqrt(eig.sum()))
    elong = float((eig[-1] + 1e-12)/(eig[0] + 1e-12))
    labels = cluster_labels(pos, cfg)
    ncomp = int(labels.max() + 1)
    largest = int(max(np.sum(labels == k) for k in range(ncomp)))
    boundary = float(gyr * (1 + 0.12*ncomp) * mass.sum())

    return dict(
        environment=env,
        time_step=int(t),
        n_components=ncomp,
        largest_component=largest,
        centroid_x=float(cen[0]),
        centroid_y=float(cen[1]),
        centroid_z=float(cen[2]),
        volume=float(mass.sum()),
        mean_B=float(np.average(st["B"], weights=mass)),
        mean_T=float(np.average(st["T"], weights=mass)),
        var_T=float(np.average((st["T"] - np.average(st["T"], weights=mass))**2, weights=mass)),
        mean_abs_M=float(np.average(np.abs(st["M"]), weights=mass)),
        sd_abs_M=float(np.sqrt(np.average((np.abs(st["M"]) - np.average(np.abs(st["M"]), weights=mass))**2, weights=mass))),
        inside_outside_M_contrast=float(np.average(np.abs(st["M"]), weights=mass) - np.mean(np.abs(st["M"])) + 1.0),
        gyration=gyr,
        elongation=elong,
        boundary_proxy=boundary,
        mean_resource=float(resource_at(pos, p, t).mean()),
        mean_residence=float(residence_at(pos, p, t).mean()),
        mean_shear=float(shear_at(pos, p, t).mean()),
        flow_strength=float(p["flow"]),
        shear_strength=float(p["shear"]),
        residence_strength=float(p["residence"]),
        patch_strength=float(p["patch"]),
    )


def simulate_environment(release: Dict, cfg: Dict, env: str, seed: int, logger: Logger) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    st = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in release.items()}
    p = env_params(env)
    rows = [feature_row(st, cfg, env, p, 0)]
    steps = cfg["open_steps"]
    progress_every = max(1, steps//5)
    for t in range(1, steps + 1):
        open_step(st, cfg, p, rng, t)
        if t % cfg["sample_interval"] == 0:
            rows.append(feature_row(st, cfg, env, p, t))
        if t % progress_every == 0:
            logger.log(f"    {env} progress {t}/{steps}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------

def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for env, g in df.groupby("environment", sort=False):
        g = g.sort_values("time_step").copy().reset_index(drop=True)
        for c in [
            "centroid_x", "centroid_y", "centroid_z", "volume", "gyration", "elongation",
            "n_components", "mean_B", "mean_T", "var_T", "mean_abs_M", "sd_abs_M",
            "inside_outside_M_contrast", "boundary_proxy"
        ]:
            g[f"d_{c}"] = g[c].diff().fillna(0.0)

        dx, dy, dz = g["d_centroid_x"], g["d_centroid_y"], g["d_centroid_z"]
        g["motion_speed"] = np.sqrt(dx*dx + dy*dy + dz*dz)
        g["motion_accel"] = g["motion_speed"].diff().fillna(0.0)
        g["deformation_velocity"] = np.sqrt(g["d_gyration"]**2 + (0.02*g["d_elongation"].clip(-100, 100))**2)
        g["volume_velocity"] = g["d_volume"]
        g["component_event"] = (g["d_n_components"].abs() > 0).astype(int)

        # Stages
        n = g["n_components"].to_numpy()
        seen_multi = False
        ref_idx = None
        for i, val in enumerate(n):
            if val > 1:
                seen_multi = True
            if seen_multi and i > 0 and val == 1:
                ref_idx = i
                break

        stages = []
        for i, val in enumerate(n):
            if i == 0:
                stage = "release"
            elif ref_idx is not None and i == ref_idx:
                stage = "refusion"
            elif ref_idx is not None and i > ref_idx and val == 1:
                stage = "post_refusion"
            elif val > 1:
                stage = "multicomponent"
            else:
                stage = "single_component"
            stages.append(stage)
        g["observed_stage"] = stages
        g["refusion_step"] = int(g.loc[g["observed_stage"] == "refusion", "time_step"].iloc[0]) if (g["observed_stage"] == "refusion").any() else np.nan
        out.append(g)

    return pd.concat(out, ignore_index=True)


MOTOR_COLS = [
    "d_centroid_x", "d_centroid_y", "d_centroid_z",
    "motion_speed", "motion_accel",
    "deformation_velocity", "volume_velocity",
    "d_gyration", "d_elongation",
]

STRUCTURE_COLS_ALL = [
    "d_mean_B", "d_mean_T", "d_var_T", "d_mean_abs_M",
    "d_sd_abs_M", "d_inside_outside_M_contrast", "d_boundary_proxy",
]

STRUCTURE_GROUPS = {
    "all_structure": STRUCTURE_COLS_ALL,
    "membrane_T": ["d_mean_T", "d_var_T"],
    "membrane_B": ["d_mean_B"],
    "internal_M": ["d_mean_abs_M", "d_sd_abs_M", "d_inside_outside_M_contrast"],
    "boundary": ["d_boundary_proxy"],
}


# ---------------------------------------------------------------------
# Delay predictor and A_cell
# ---------------------------------------------------------------------

def winsorize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    if len(X) == 0:
        return X
    lo = np.nanpercentile(X, 1, axis=0)
    hi = np.nanpercentile(X, 99, axis=0)
    return np.clip(X, lo, hi)


def align_xy(U: np.ndarray, Y: np.ndarray, tau: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if tau == 0:
        return U.copy(), Y.copy(), np.arange(len(Y))
    return U[:-tau].copy(), Y[tau:].copy(), np.arange(tau, len(Y))


def z_train_apply(Xtr: np.ndarray, Xte: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (Xtr - mu)/sd, (Xte - mu)/sd


def ridge_predict(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, lam: float) -> np.ndarray:
    Xtr_i = np.c_[np.ones(len(Xtr)), Xtr]
    Xte_i = np.c_[np.ones(len(Xte)), Xte]
    reg = lam*np.eye(Xtr_i.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.pinv(Xtr_i.T @ Xtr_i + reg) @ Xtr_i.T @ Ytr
    return Xte_i @ beta


def cv_error(U: np.ndarray, Y: np.ndarray, tau: int, folds: int, lam: float) -> float:
    X, YY, _ = align_xy(U, Y, tau)
    n = len(X)
    if n < max(8, folds + 2):
        return np.nan
    folds = max(2, min(folds, max(2, n//3)))
    idx = np.arange(n)
    splits = np.array_split(idx, folds)
    errs = []
    for te in splits:
        tr = np.setdiff1d(idx, te)
        Xtr0, Xte0 = X[tr], X[te]
        Ytr0, Yte0 = YY[tr], YY[te]
        Xtr, Xte = z_train_apply(Xtr0, Xte0)
        Ytr, Yte = z_train_apply(Ytr0, Yte0)
        pred = ridge_predict(Xtr, Ytr, Xte, lam)
        mse = np.mean((Yte - pred)**2)
        var = np.mean((Yte - Ytr.mean(axis=0))**2) + 1e-12
        errs.append(float(np.sqrt(mse/var)))
    return float(np.mean(errs))


def delay_surface(U: np.ndarray, Y: np.ndarray, cfg: Dict) -> pd.DataFrame:
    rows = []
    for tau in range(cfg["max_delay"] + 1):
        rows.append(dict(delay=tau, cv_norm_rmse=cv_error(U, Y, tau, cfg["cv_folds"], cfg["ridge_lambda"])))
    return pd.DataFrame(rows)


def residuals_full(U: np.ndarray, Y: np.ndarray, tau: int, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    X, YY, idx = align_xy(U, Y, tau)
    if len(X) < 8:
        return idx, np.full(len(X), np.nan)
    Xz, _ = z_train_apply(X, X)
    Yz, _ = z_train_apply(YY, YY)
    pred = ridge_predict(Xz, Yz, Xz, lam)
    res = np.sqrt(np.mean((Yz - pred)**2, axis=1))
    return idx, res


def a_cell_timeseries(U: np.ndarray, Y: np.ndarray, tau_fast: int, tau_slow: int, cfg: Dict) -> pd.DataFrame:
    idx_f, rf = residuals_full(U, Y, tau_fast, cfg["ridge_lambda"])
    idx_s, rs = residuals_full(U, Y, tau_slow, cfg["ridge_lambda"])
    common = np.intersect1d(idx_f, idx_s)
    mf = {int(i): float(v) for i, v in zip(idx_f, rf)}
    ms = {int(i): float(v) for i, v in zip(idx_s, rs)}
    rows = []
    for i in common:
        ef, es = mf[int(i)], ms[int(i)]
        rows.append(dict(
            aligned_index=int(i),
            epsilon_fast=ef,
            epsilon_slow=es,
            A_cell_raw=es - ef,
            A_cell_norm=(es - ef)/(es + ef + 1e-12),
        ))
    return pd.DataFrame(rows)


def choose_fast_slow(surf: pd.DataFrame, cfg: Dict) -> Tuple[int, int]:
    s = surf.dropna().copy()
    if s.empty:
        return -1, -1
    fast = s[s["delay"] <= cfg["fast_delay_max"]]
    slow = s[s["delay"] > cfg["fast_delay_max"]]
    if fast.empty or slow.empty:
        return -1, -1
    tau_fast = int(fast.loc[fast["cv_norm_rmse"].idxmin(), "delay"])
    tau_slow = int(slow.loc[slow["cv_norm_rmse"].idxmin(), "delay"])
    return tau_fast, tau_slow


def circular_null(U: np.ndarray, Y: np.ndarray, tau_fast: int, tau_slow: int, cfg: Dict, rng: np.random.Generator) -> pd.DataFrame:
    n = len(U)
    rows = []
    if n < tau_slow + 10:
        return pd.DataFrame()
    for _ in range(cfg["null_permutations"]):
        shift = int(rng.integers(tau_slow + 2, max(tau_slow + 3, n - 2)))
        U0 = np.roll(U, shift, axis=0)
        ts = a_cell_timeseries(U0, Y, tau_fast, tau_slow, cfg)
        if len(ts):
            rows.append(dict(
                null_mean_A=float(ts["A_cell_norm"].mean()),
                null_abs_mean_A=float(abs(ts["A_cell_norm"].mean())),
                null_mean_abs_A=float(ts["A_cell_norm"].abs().mean()),
            ))
    return pd.DataFrame(rows)


def phase_label(a: float, threshold: float) -> str:
    if not np.isfinite(a) or not np.isfinite(threshold):
        return "undefined"
    if a > threshold:
        return "fast_delay_dominant"
    if a < -threshold:
        return "slow_delay_dominant"
    return "undefined"


def assay_one(df_env: pd.DataFrame, cfg: Dict, rng: np.random.Generator, consequence_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g = df_env.sort_values("time_step").copy().reset_index(drop=True)
    # remove first diff-zero row for predictor fitting
    gg = g.iloc[1:].copy().reset_index(drop=True)
    U = winsorize(gg[MOTOR_COLS].to_numpy(float))
    Y = winsorize(gg[consequence_cols].to_numpy(float))

    surf = delay_surface(U, Y, cfg)
    tau_fast, tau_slow = choose_fast_slow(surf, cfg)

    deg_rows = []
    for tau in range(min(cfg["max_delay"], 8) + 1):
        ts0 = a_cell_timeseries(U, Y, tau, tau, cfg)
        deg_rows.append(dict(
            tau=tau,
            max_abs_A_delta0=float(ts0["A_cell_norm"].abs().max()) if len(ts0) else np.nan,
            mean_abs_A_delta0=float(ts0["A_cell_norm"].abs().mean()) if len(ts0) else np.nan,
        ))
    deg = pd.DataFrame(deg_rows)

    if tau_fast < 0 or tau_slow < 0:
        return surf, pd.DataFrame(), deg, pd.DataFrame()

    ts = a_cell_timeseries(U, Y, tau_fast, tau_slow, cfg)
    if ts.empty:
        return surf, ts, deg, pd.DataFrame()

    null = circular_null(U, Y, tau_fast, tau_slow, cfg, rng)
    threshold = float(np.nanpercentile(null["null_abs_mean_A"], 95)) if len(null) else np.nan
    ts["threshold_abs_mean_A"] = threshold
    ts["tau_fast"] = tau_fast
    ts["tau_slow"] = tau_slow
    ts["delta_tau"] = tau_slow - tau_fast

    # attach observed time/stage using aligned index into gg
    time_rows = []
    for idx in ts["aligned_index"].to_numpy(int):
        r = gg.iloc[idx]
        time_rows.append(dict(
            environment=r["environment"],
            time_step=float(r["time_step"]),
            n_components=float(r["n_components"]),
            observed_stage=str(r["observed_stage"]),
            refusion_step=float(r["refusion_step"]) if np.isfinite(r["refusion_step"]) else np.nan,
        ))
    ts = pd.concat([pd.DataFrame(time_rows), ts.reset_index(drop=True)], axis=1)
    ts["phase"] = [phase_label(a, threshold) for a in ts["A_cell_norm"]]
    return surf, ts, deg, null


def summarize_env(df_env: pd.DataFrame, ts: pd.DataFrame, deg: pd.DataFrame) -> Dict:
    env = str(df_env["environment"].iloc[0])
    if ts.empty:
        return dict(environment=env, valid=0)
    vc = ts["phase"].value_counts(normalize=True).to_dict()
    mean_a = float(ts["A_cell_norm"].mean())
    threshold = float(ts["threshold_abs_mean_A"].iloc[0])
    if mean_a > threshold:
        dom = "fast_delay_dominant"
    elif mean_a < -threshold:
        dom = "slow_delay_dominant"
    else:
        dom = "undefined"
    return dict(
        environment=env,
        valid=1,
        release_components=int(df_env["n_components"].iloc[0]),
        max_components=int(df_env["n_components"].max()),
        multicomponent_windows=int((df_env["n_components"] > 1).sum()),
        refusion_step=float(df_env["refusion_step"].dropna().iloc[0]) if df_env["refusion_step"].notna().any() else np.nan,
        final_components=int(df_env["n_components"].iloc[-1]),
        tau_fast=int(ts["tau_fast"].iloc[0]),
        tau_slow=int(ts["tau_slow"].iloc[0]),
        delta_tau=int(ts["delta_tau"].iloc[0]),
        mean_A_cell=float(ts["A_cell_norm"].mean()),
        median_A_cell=float(ts["A_cell_norm"].median()),
        mean_abs_A_cell=float(ts["A_cell_norm"].abs().mean()),
        max_abs_A_cell=float(ts["A_cell_norm"].abs().max()),
        threshold_abs_mean_A=threshold,
        dominant_phase=dom,
        fraction_fast=float(vc.get("fast_delay_dominant", 0.0)),
        fraction_slow=float(vc.get("slow_delay_dominant", 0.0)),
        fraction_undefined=float(vc.get("undefined", 0.0)),
        max_abs_A_delta0=float(deg["max_abs_A_delta0"].max()) if len(deg) else np.nan,
    )


def classify(row: pd.Series) -> str:
    if not row.get("valid", 0):
        return "INVALID"
    if row["max_abs_A_delta0"] > 1e-10:
        return "INVALID_DEGENERACY_CHECK_FAILED"
    if row["delta_tau"] <= 0:
        return "DEGENERATE_NO_DELAY_ASYMMETRY"
    if row["dominant_phase"] == "fast_delay_dominant":
        return "FAST_DELAY_A_CELL_SEED"
    if row["dominant_phase"] == "slow_delay_dominant":
        return "SLOW_DELAY_A_CELL_SEED"
    if max(row["fraction_fast"], row["fraction_slow"]) >= 0.30:
        return "LOCAL_STAGE_SPECIFIC_A_CELL_SEED"
    return "NO_CLEAR_A_CELL_SIGNAL"


def stagewise(ts_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (env, stage), g in ts_all.groupby(["environment", "observed_stage"], sort=False):
        vc = g["phase"].value_counts(normalize=True).to_dict()
        rows.append(dict(
            environment=env,
            observed_stage=stage,
            n_windows=int(len(g)),
            mean_A_cell=float(g["A_cell_norm"].mean()),
            median_A_cell=float(g["A_cell_norm"].median()),
            mean_abs_A_cell=float(g["A_cell_norm"].abs().mean()),
            fraction_fast=float(vc.get("fast_delay_dominant", 0.0)),
            fraction_slow=float(vc.get("slow_delay_dominant", 0.0)),
            fraction_undefined=float(vc.get("undefined", 0.0)),
        ))
    return pd.DataFrame(rows)


def refusion_locked(ts_all: pd.DataFrame) -> pd.DataFrame:
    x = ts_all.copy()
    x["relative_to_refusion"] = x["time_step"] - x["refusion_step"]
    bins = [
        ("pre_refusion_far", -10**9, -101),
        ("pre_refusion_near", -100, -1),
        ("refusion_window", -20, 20),
        ("post_refusion_near", 1, 100),
        ("post_refusion_far", 101, 10**9),
    ]
    rows = []
    for env, g0 in x.groupby("environment", sort=False):
        for label, lo, hi in bins:
            g = g0[(g0["relative_to_refusion"] >= lo) & (g0["relative_to_refusion"] <= hi)]
            if len(g) == 0:
                continue
            vc = g["phase"].value_counts(normalize=True).to_dict()
            rows.append(dict(
                environment=env,
                refusion_locked_window=label,
                n_windows=int(len(g)),
                mean_A_cell=float(g["A_cell_norm"].mean()),
                mean_abs_A_cell=float(g["A_cell_norm"].abs().mean()),
                fraction_fast=float(vc.get("fast_delay_dominant", 0.0)),
                fraction_slow=float(vc.get("slow_delay_dominant", 0.0)),
                fraction_undefined=float(vc.get("undefined", 0.0)),
            ))
    return pd.DataFrame(rows)


def consequence_specific(feats: pd.DataFrame, cfg: Dict, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for env, g in feats.groupby("environment", sort=False):
        for name, cols in STRUCTURE_GROUPS.items():
            surf, ts, deg, null = assay_one(g, cfg, rng, cols)
            if ts.empty:
                continue
            vc = ts["phase"].value_counts(normalize=True).to_dict()
            rows.append(dict(
                environment=env,
                consequence_group=name,
                tau_fast=int(ts["tau_fast"].iloc[0]),
                tau_slow=int(ts["tau_slow"].iloc[0]),
                delta_tau=int(ts["delta_tau"].iloc[0]),
                mean_A_cell=float(ts["A_cell_norm"].mean()),
                mean_abs_A_cell=float(ts["A_cell_norm"].abs().mean()),
                dominant_phase="fast_delay_dominant" if ts["A_cell_norm"].mean() > ts["threshold_abs_mean_A"].iloc[0] else ("slow_delay_dominant" if ts["A_cell_norm"].mean() < -ts["threshold_abs_mean_A"].iloc[0] else "undefined"),
                fraction_fast=float(vc.get("fast_delay_dominant", 0.0)),
                fraction_slow=float(vc.get("slow_delay_dominant", 0.0)),
                fraction_undefined=float(vc.get("undefined", 0.0)),
            ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Reporting / figures
# ---------------------------------------------------------------------

def write_start(outdir: Path, summary: pd.DataFrame):
    def f(x, nd=3):
        try:
            if pd.isna(x):
                return ""
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    lines = []
    lines.append("# 00 START HERE — Cell-model agency-index assay from scratch\n")
    lines.append("This is a fresh simulation and analysis. It does not search old CSV files.\n")
    lines.append("The assay applies the agency-attribution index structure to the passive cell/protocell model.\n")
    lines.append("\n## Definition\n")
    lines.append("Observed passive component/aggregate motion is treated as the motor-command analogue. Later structural changes are treated as consequences.\n")
    lines.append("\n```text\nA_cell(t) = |epsilon_slow(t)| - |epsilon_fast(t)|\n```\n")
    lines.append("Positive A_cell: fast-delay predictor explains structural consequence better. Negative A_cell: slow-delay predictor explains it better. Near zero: undefined.\n")
    lines.append("\n## Main result table\n")
    lines.append("| Environment | Signal class | τ_fast | τ_slow | Δτ | mean A_cell | null | fast frac | slow frac | undefined | refusion | final comp | Δτ=0 max |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in summary.iterrows():
        lines.append(
            f"| {r.environment} | {r.signal_class} | {f(r.tau_fast,0)} | {f(r.tau_slow,0)} | {f(r.delta_tau,0)} | "
            f"{f(r.mean_A_cell)} | {f(r.threshold_abs_mean_A)} | {f(r.fraction_fast)} | {f(r.fraction_slow)} | "
            f"{f(r.fraction_undefined)} | {f(r.refusion_step,0)} | {f(r.final_components,0)} | {f(r.max_abs_A_delta0,8)} |"
        )
    lines.append("\n## Direct output files\n")
    for fn in [
        "01_AGENCY_INDEX_BY_ENVIRONMENT.csv",
        "02_STAGEWISE_AGENCY_INDEX.csv",
        "03_REFUSION_LOCKED_AGENCY_INDEX.csv",
        "04_CONSEQUENCE_SPECIFIC_AGENCY_INDEX.csv",
        "05_DELAY_ERROR_SURFACE.csv",
        "06_DELTA_TAU_DEGENERACY_CHECK.csv",
        "07_FULL_A_CELL_TIMESERIES.csv",
        "08_CELL_MODEL_TIMESERIES.csv",
        "01_A_cell_by_environment.png",
        "02_A_cell_timeseries.png",
        "03_stagewise_A_cell.png",
        "04_refusion_locked_A_cell.png",
        "05_delay_error_surface.png",
        "06_consequence_specific_A_cell.png",
        "07_component_count_over_time.png",
    ]:
        lines.append(f"- `{fn}`")
    (outdir / "00_START_HERE_CELL_AGENCY_INDEX_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    (outdir / "00_OPEN_THIS_FIRST.txt").write_text("Open 00_START_HERE_CELL_AGENCY_INDEX_RESULTS.md first.\n", encoding="utf-8")


def plot_all(outdir: Path, summary: pd.DataFrame, ts: pd.DataFrame, stage: pd.DataFrame, ref: pd.DataFrame, surf: pd.DataFrame, cons: pd.DataFrame, feats: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(summary["environment"], summary["mean_A_cell"])
    ax.axhline(0, linewidth=1)
    ax.set_ylabel("Mean A_cell")
    ax.set_title("01 A_cell by environment")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(outdir / "01_A_cell_by_environment.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for env, g in ts.groupby("environment", sort=False):
        ax.plot(g["time_step"], g["A_cell_norm"], label=env)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Time step")
    ax.set_ylabel("A_cell")
    ax.set_title("02 Time-resolved A_cell")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(outdir / "02_A_cell_timeseries.png", dpi=180)
    plt.close(fig)

    if len(stage):
        pivot = stage.pivot_table(index="environment", columns="observed_stage", values="mean_A_cell", aggfunc="mean").fillna(0)
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(pivot.to_numpy(), aspect="auto")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
        ax.set_title("03 Stagewise A_cell")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(outdir / "03_stagewise_A_cell.png", dpi=180)
        plt.close(fig)

    if len(ref):
        order = ["pre_refusion_far", "pre_refusion_near", "refusion_window", "post_refusion_near", "post_refusion_far"]
        fig, ax = plt.subplots(figsize=(10, 6))
        for env, g in ref.groupby("environment", sort=False):
            vals = []
            for w in order:
                h = g[g["refusion_locked_window"] == w]
                vals.append(float(h["mean_A_cell"].iloc[0]) if len(h) else np.nan)
            ax.plot(range(len(order)), vals, marker="o", label=env)
        ax.axhline(0, linewidth=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=35, ha="right")
        ax.set_ylabel("Mean A_cell")
        ax.set_title("04 Refusion-locked A_cell")
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.savefig(outdir / "04_refusion_locked_A_cell.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for env, g in surf.groupby("environment", sort=False):
        ax.plot(g["delay"], g["cv_norm_rmse"], marker="o", label=env)
    ax.set_xlabel("Delay τ")
    ax.set_ylabel("CV normalized RMSE")
    ax.set_title("05 Delay-error surface")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(outdir / "05_delay_error_surface.png", dpi=180)
    plt.close(fig)

    if len(cons):
        fig, ax = plt.subplots(figsize=(10, 7))
        labels = cons["environment"] + " / " + cons["consequence_group"]
        ax.barh(labels, cons["mean_A_cell"])
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Mean A_cell")
        ax.set_title("06 Consequence-specific A_cell")
        fig.tight_layout()
        fig.savefig(outdir / "06_consequence_specific_A_cell.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for env, g in feats.groupby("environment", sort=False):
        ax.plot(g["time_step"], g["n_components"], label=env)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Component count")
    ax.set_title("07 Component count over time")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(outdir / "07_component_count_over_time.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def run(args):
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    logger = Logger(outdir)
    try:
        cfg = make_config(args.mode, args.seed)
        (outdir / "00_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        rng = np.random.default_rng(args.seed)

        logger.log("START fresh cell-model agency-index assay")
        logger.log(f"CONFIG: {cfg}")

        logger.log("STEP 1/9: generating fixed 10-hole release state")
        release = initial_state(cfg, rng)
        formation_phase(release, cfg, rng, logger)

        logger.log("STEP 2/9: running six passive open-sea environments")
        dfs = []
        for i, env in enumerate(ENVIRONMENTS, 1):
            logger.log(f"  environment {i}/6: {env}")
            dfs.append(simulate_environment(release, cfg, env, cfg["seed"] + 1000 + i*17, logger))
        raw = pd.concat(dfs, ignore_index=True)

        logger.log("STEP 3/9: deriving motion and structural consequence features")
        feats = derive_features(raw)

        logger.log("STEP 4/9: computing A_cell by environment")
        env_rows = []
        ts_all = []
        surf_all = []
        deg_all = []
        null_all = []
        for env, g in feats.groupby("environment", sort=False):
            logger.log(f"  A_cell assay: {env}")
            surf, ts, deg, null = assay_one(g, cfg, rng, STRUCTURE_COLS_ALL)
            surf.insert(0, "environment", env)
            deg.insert(0, "environment", env)
            if len(null):
                null.insert(0, "environment", env)
            surf_all.append(surf)
            deg_all.append(deg)
            if len(null):
                null_all.append(null)
            if not ts.empty:
                ts_all.append(ts)
                env_rows.append(summarize_env(g, ts, deg))

        summary = pd.DataFrame(env_rows)
        summary["signal_class"] = [classify(r) for _, r in summary.iterrows()]
        ts_all = pd.concat(ts_all, ignore_index=True)
        surf_all = pd.concat(surf_all, ignore_index=True)
        deg_all = pd.concat(deg_all, ignore_index=True)
        null_all = pd.concat(null_all, ignore_index=True) if null_all else pd.DataFrame()

        logger.log("STEP 5/9: stagewise and refusion-locked summaries")
        stage = stagewise(ts_all)
        ref = refusion_locked(ts_all)

        logger.log("STEP 6/9: consequence-specific A_cell")
        cons = consequence_specific(feats, cfg, rng)

        logger.log("STEP 7/9: writing CSV outputs")
        summary.to_csv(outdir / "01_AGENCY_INDEX_BY_ENVIRONMENT.csv", index=False)
        stage.to_csv(outdir / "02_STAGEWISE_AGENCY_INDEX.csv", index=False)
        ref.to_csv(outdir / "03_REFUSION_LOCKED_AGENCY_INDEX.csv", index=False)
        cons.to_csv(outdir / "04_CONSEQUENCE_SPECIFIC_AGENCY_INDEX.csv", index=False)
        surf_all.to_csv(outdir / "05_DELAY_ERROR_SURFACE.csv", index=False)
        deg_all.to_csv(outdir / "06_DELTA_TAU_DEGENERACY_CHECK.csv", index=False)
        ts_all.to_csv(outdir / "07_FULL_A_CELL_TIMESERIES.csv", index=False)
        feats.to_csv(outdir / "08_CELL_MODEL_TIMESERIES.csv", index=False)
        null_all.to_csv(outdir / "09_NULL_DISTRIBUTIONS.csv", index=False)

        logger.log("STEP 8/9: generating figures")
        plot_all(outdir, summary, ts_all, stage, ref, surf_all, cons, feats)

        logger.log("STEP 9/9: writing START_HERE report")
        write_start(outdir, summary)

        logger.log(f"DONE: outputs saved to {outdir}")
        logger.log(f"OPEN FIRST: {outdir / '00_START_HERE_CELL_AGENCY_INDEX_RESULTS.md'}")
    finally:
        logger.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "main"], default="smoke")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_cell_agency_index_integrated_controls.py

Integrated controlled assay for A_cell / T-dependent A_Tcell.

One simulation. Same data. Multiple controls.

No old CSV search.
No agency variable.
No action command.
No intention, reproduction, fitness, or self-model.

Observed passive movement is the motor-command analogue.
Later structural change is the consequence.

A(t) = |epsilon_slow(t)| - |epsilon_fast(t)|
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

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
            null_permutations=40,
            cluster_distance=0.145,
            initial_ring_radius=0.24,
            surface_tension=0.034,
            brownian=0.0035,
            base_tau_fast_T=1,
            max_tau_T=14,
            event_exclusion_steps=30,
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
            max_delay=24,
            fast_delay_max=4,
            cv_folds=5,
            ridge_lambda=1e-3,
            null_permutations=140,
            cluster_distance=0.145,
            initial_ring_radius=0.24,
            surface_tension=0.034,
            brownian=0.0035,
            base_tau_fast_T=1,
            max_tau_T=24,
            event_exclusion_steps=50,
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
        load=np.zeros((260, n)),
    )


def resource_at(pos, p, t):
    val = np.full(len(pos), p["resource_base"])
    if p["patch"] <= 0:
        return val
    centers = np.array([[0.25,0.30,0.50],[0.74,0.64,0.48],[0.52,0.80,0.60]])
    widths = np.array([0.13,0.16,0.12])
    for k,c in enumerate(centers):
        d2 = np.sum((pos-c)**2, axis=1)
        amp = p["patch"]*(0.30 + 0.07*np.sin(0.010*t+k))
        val += amp*np.exp(-d2/(2*widths[k]**2))
    return val


def residence_at(pos, p, t):
    c = np.array([0.50+0.08*np.sin(0.004*t),0.50,0.50])
    return p["residence"]*np.exp(-np.sum((pos-c)**2, axis=1)/(2*0.20**2))


def shear_at(pos, p, t):
    x = pos[:,0]; y = pos[:,1]
    spatial = np.abs(np.sin(8*x+0.013*t)*np.cos(7*y-0.009*t))
    return p["shear"]*(0.55+spatial)


def flow_at(pos, p, t):
    x = pos[:,0]-0.5
    y = pos[:,1]-0.5
    drift = np.zeros_like(pos)
    drift[:,0] = p["flow"]*(0.38*np.sin(0.013*t)+0.22)
    drift[:,1] = p["flow"]*(0.34*np.cos(0.011*t))
    drift[:,2] = p["flow"]*(0.14*np.sin(0.007*t))

    vortex = np.zeros_like(pos)
    vortex[:,0] = -p["vortex"]*p["flow"]*y
    vortex[:,1] =  p["vortex"]*p["flow"]*x
    vortex[:,2] =  0.35*p["vortex"]*p["flow"]*np.sin(6*x+0.010*t)

    sh = shear_at(pos,p,t)
    shear_vec = np.zeros_like(pos)
    shear_vec[:,0] = sh*x
    shear_vec[:,1] = -0.45*sh*y
    shear_vec[:,2] = 0.20*sh*np.sin(5*(x+y))

    return drift + vortex + shear_vec


def passive_pair_forces(pos, cfg, p):
    n = len(pos)
    f = np.zeros_like(pos)
    center = pos.mean(axis=0)
    f += cfg["surface_tension"]*(1.0+0.50*p["residence"])*(center-pos)
    for i in range(n):
        diff = pos-pos[i]
        dist = np.linalg.norm(diff, axis=1)+1e-12
        mask = np.arange(n) != i
        close = (dist < 0.070) & mask
        if close.any():
            f[i] -= np.sum(diff[close]/dist[close,None]*(0.022*(0.070-dist[close]))[:,None], axis=0)
        mid = (dist >= 0.070) & (dist < 0.30) & mask
        if mid.any():
            f[i] += np.sum(diff[mid]/dist[mid,None]*(0.0030*(dist[mid]-0.070))[:,None], axis=0)
    return f


def cluster_labels(pos, cfg):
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
            d = np.linalg.norm(pos-pos[j], axis=1)
            ns = np.where((d < cfg["cluster_distance"]) & (labels < 0))[0]
            for k in ns:
                labels[k] = cid
                stack.append(k)
        cid += 1
    return labels


def formation_phase(st, cfg, rng, logger):
    steps = cfg["formation_steps"]
    for t in range(steps):
        dt = cfg["dt"]
        st["B"] += dt*(0.12*(0.57-st["B"]) + rng.normal(0,0.0018,len(st["B"])))
        st["T"] += dt*(0.11*st["B"] - 0.045*st["T"])
        st["M"] += dt*(0.07*st["B"]*st["T"] - 0.028*(st["M"]-1.0))
        st["B"] = np.clip(st["B"],0.02,1.80)
        st["T"] = np.clip(st["T"],0.01,1.50)
        st["M"] = np.clip(st["M"],0.01,4.00)
        if (t+1) % max(1, steps//10) == 0:
            logger.log(f"  formation progress {t+1}/{steps}")


def open_step(st, cfg, p, rng, t):
    pos = st["pos"]
    dt = cfg["dt"]
    res = resource_at(pos,p,t)
    residence = residence_at(pos,p,t)
    sh = shear_at(pos,p,t)

    vel = (0.88 - 0.18*np.clip(residence,0,1))[:,None]*st["vel"]
    vel += flow_at(pos,p,t)
    vel += passive_pair_forces(pos,cfg,p)
    vel += rng.normal(0,cfg["brownian"],size=pos.shape)*(1.0+2.2*sh[:,None])

    pos2 = pos + dt*vel
    for d in range(3):
        hit = (pos2[:,d] < 0.04) | (pos2[:,d] > 0.96)
        vel[hit,d] *= -0.55
    pos2 = np.clip(pos2,0.04,0.96)

    speed = np.linalg.norm(vel, axis=1)
    load = np.roll(st["load"],1,axis=0)
    load[0] = speed
    slow_lag = min(int(3+round(6*p["slow_gain"])), load.shape[0]-1)
    fast_load = load[1]
    slow_load = load[slow_lag]

    slow_w = np.clip(0.12+p["slow_gain"]+2.0*np.mean(residence),0.05,1.35)
    fast_w = np.clip(0.88-0.45*p["slow_gain"]+0.12*res,0.05,1.15)

    dB = dt*(0.088*res + 0.040*residence - 0.090*sh - 0.023*fast_load - 0.011*(st["B"]-0.50))
    dT = dt*(0.052*st["B"] + 0.018*st["M"] - 0.072*sh*fast_load
             + 0.052*fast_w*fast_load - 0.034*slow_w*slow_load - 0.018*(st["T"]-0.33))
    dM = dt*(0.050*st["B"]*st["T"] + 0.020*residence + 0.050*slow_w*slow_load
             - 0.020*sh - 0.030*(st["M"]-1.0))

    st["pos"] = pos2
    st["vel"] = vel
    st["load"] = load
    st["B"] = np.clip(st["B"]+dB+rng.normal(0,0.0008,len(st["B"])),0.02,1.80)
    st["T"] = np.clip(st["T"]+dT+rng.normal(0,0.0008,len(st["T"])),0.01,1.50)
    st["M"] = np.clip(st["M"]+dM+rng.normal(0,0.0010,len(st["M"])),0.01,4.00)
    st["mass"] = np.clip(st["mass"]+dt*(0.010*res - 0.012*sh + 0.004*residence),0.50,2.20)


def feature_row(st, cfg, env, p, t):
    pos = st["pos"]
    mass = st["mass"]
    w = mass/(mass.sum()+1e-12)
    cen = np.sum(pos*w[:,None], axis=0)
    centered = pos-cen
    cov = (centered*w[:,None]).T @ centered
    eig = np.sort(np.maximum(np.linalg.eigvalsh(cov),0))
    gyr = float(np.sqrt(eig.sum()))
    elong = float((eig[-1]+1e-12)/(eig[0]+1e-12))
    labels = cluster_labels(pos,cfg)
    ncomp = int(labels.max()+1)
    largest = int(max(np.sum(labels==k) for k in range(ncomp)))
    boundary = float(gyr*(1+0.12*ncomp)*mass.sum())

    T = st["T"]
    M = np.abs(st["M"])
    mean_T = float(np.average(T, weights=mass))
    sd_T = float(np.sqrt(np.average((T-mean_T)**2, weights=mass)))
    q25_T = float(np.quantile(T,0.25))
    q75_T = float(np.quantile(T,0.75))
    t_heterogeneity = sd_T/(abs(mean_T)+1e-12)
    sep_T = abs(q75_T-q25_T)/(abs(mean_T)+1e-12)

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
        mean_T=mean_T,
        sd_T=sd_T,
        var_T=float(np.average((T-mean_T)**2, weights=mass)),
        q25_T=q25_T,
        q75_T=q75_T,
        T_heterogeneity=t_heterogeneity,
        T_separation=sep_T,
        mean_abs_M=float(np.average(M, weights=mass)),
        sd_abs_M=float(np.sqrt(np.average((M-np.average(M,weights=mass))**2,weights=mass))),
        inside_outside_M_contrast=float(np.average(M, weights=mass)-np.mean(M)+1.0),
        gyration=gyr,
        elongation=elong,
        boundary_proxy=boundary,
        mean_resource=float(resource_at(pos,p,t).mean()),
        mean_residence=float(residence_at(pos,p,t).mean()),
        mean_shear=float(shear_at(pos,p,t).mean()),
        flow_strength=float(p["flow"]),
        shear_strength=float(p["shear"]),
        residence_strength=float(p["residence"]),
        patch_strength=float(p["patch"]),
    )


def simulate_environment(release, cfg, env, seed, logger):
    rng = np.random.default_rng(seed)
    st = {k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in release.items()}
    p = env_params(env)
    rows = [feature_row(st,cfg,env,p,0)]
    steps = cfg["open_steps"]
    for t in range(1, steps+1):
        open_step(st,cfg,p,rng,t)
        if t % cfg["sample_interval"] == 0:
            rows.append(feature_row(st,cfg,env,p,t))
        if t % max(1,steps//5) == 0:
            logger.log(f"    {env} progress {t}/{steps}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Feature derivation
# ---------------------------------------------------------------------

def derive_features(raw: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    out = []
    for env,g in raw.groupby("environment", sort=False):
        g = g.sort_values("time_step").copy().reset_index(drop=True)
        for c in [
            "centroid_x","centroid_y","centroid_z","volume","gyration","elongation",
            "n_components","mean_B","mean_T","sd_T","var_T","T_heterogeneity","T_separation",
            "mean_abs_M","sd_abs_M","inside_outside_M_contrast","boundary_proxy"
        ]:
            g[f"d_{c}"] = g[c].diff().fillna(0.0)

        dx,dy,dz = g["d_centroid_x"],g["d_centroid_y"],g["d_centroid_z"]
        g["motion_speed"] = np.sqrt(dx*dx+dy*dy+dz*dz)
        g["motion_accel"] = g["motion_speed"].diff().fillna(0.0)
        g["deformation_velocity"] = np.sqrt(g["d_gyration"]**2 + (0.02*g["d_elongation"].clip(-100,100))**2)
        g["volume_velocity"] = g["d_volume"]
        g["component_event"] = (g["d_n_components"].abs()>0).astype(int)
        g["T_delay_drive_raw"] = 0.55*g["T_separation"].fillna(0.0) + 0.45*g["T_heterogeneity"].fillna(0.0)

        # stages
        n = g["n_components"].to_numpy()
        seen = False
        ref_idx = None
        for i,v in enumerate(n):
            if v > 1:
                seen = True
            if seen and i > 0 and v == 1:
                ref_idx = i
                break
        stages = []
        for i,v in enumerate(n):
            if i == 0:
                stage = "release"
            elif ref_idx is not None and i == ref_idx:
                stage = "refusion"
            elif ref_idx is not None and i > ref_idx and v == 1:
                stage = "post_refusion"
            elif v > 1:
                stage = "multicomponent"
            else:
                stage = "single_component"
            stages.append(stage)
        g["observed_stage"] = stages
        g["refusion_step"] = int(g.loc[g["observed_stage"]=="refusion","time_step"].iloc[0]) if (g["observed_stage"]=="refusion").any() else np.nan
        out.append(g)

    df = pd.concat(out, ignore_index=True)

    # Fair global T-delay mapping from same data.
    d = df["T_delay_drive_raw"].fillna(0.0).to_numpy(float)
    lo,hi = np.nanpercentile(d,5), np.nanpercentile(d,95)
    if hi - lo < 1e-12:
        norm = np.zeros_like(d)
    else:
        norm = np.clip((d-lo)/(hi-lo),0,1)
    tau_fast = int(cfg["base_tau_fast_T"])
    tau_slow = np.round(tau_fast + 1 + norm*(cfg["max_tau_T"]-tau_fast-1)).astype(int)
    df["T_delay_norm_global"] = norm
    df["tau_T_fast"] = tau_fast
    df["tau_T_slow_dynamic"] = np.clip(tau_slow, tau_fast+1, cfg["max_tau_T"])
    df["delta_tau_T_dynamic"] = df["tau_T_slow_dynamic"] - df["tau_T_fast"]

    # Event exclusion mask: remove component-event and refusion windows.
    df["exclude_event_window"] = 0
    for env,g in df.groupby("environment", sort=False):
        event_times = set(g.loc[g["component_event"]==1, "time_step"].astype(float).tolist())
        if g["refusion_step"].notna().any():
            event_times.add(float(g["refusion_step"].dropna().iloc[0]))
        idxs = []
        for idx,row in g.iterrows():
            if any(abs(float(row["time_step"])-et) <= cfg["event_exclusion_steps"] for et in event_times):
                idxs.append(idx)
        df.loc[idxs, "exclude_event_window"] = 1

    return df


MOTOR_COLS = [
    "d_centroid_x","d_centroid_y","d_centroid_z",
    "motion_speed","motion_accel","deformation_velocity","volume_velocity",
    "d_gyration","d_elongation"
]

STRUCTURE_COLS = [
    "d_mean_B","d_mean_T","d_var_T","d_mean_abs_M","d_sd_abs_M",
    "d_inside_outside_M_contrast","d_boundary_proxy"
]

STRUCTURE_GROUPS = {
    "all_structure": STRUCTURE_COLS,
    "membrane_T": ["d_mean_T","d_var_T"],
    "membrane_B": ["d_mean_B"],
    "internal_M": ["d_mean_abs_M","d_sd_abs_M","d_inside_outside_M_contrast"],
    "boundary": ["d_boundary_proxy"],
}


# ---------------------------------------------------------------------
# Predictive model utilities
# ---------------------------------------------------------------------

def winsorize(X):
    X = np.asarray(X, dtype=float).copy()
    if len(X) == 0:
        return X
    lo = np.nanpercentile(X,1,axis=0)
    hi = np.nanpercentile(X,99,axis=0)
    return np.clip(X,lo,hi)


def z_train_apply(Xtr,Xte):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd<1e-8] = 1.0
    return (Xtr-mu)/sd, (Xte-mu)/sd


def ridge_predict(Xtr,Ytr,Xte,lam):
    Xtr_i = np.c_[np.ones(len(Xtr)),Xtr]
    Xte_i = np.c_[np.ones(len(Xte)),Xte]
    reg = lam*np.eye(Xtr_i.shape[1])
    reg[0,0] = 0.0
    beta = np.linalg.pinv(Xtr_i.T@Xtr_i + reg) @ Xtr_i.T @ Ytr
    return Xte_i @ beta


def fixed_align(U,Y,tau):
    if tau == 0:
        return U.copy(),Y.copy(),np.arange(len(Y))
    return U[:-tau].copy(),Y[tau:].copy(),np.arange(tau,len(Y))


def dynamic_align(U,Y,tau_vec):
    X = []
    YY = []
    idxs = []
    n = len(Y)
    for t in range(n):
        tau = int(tau_vec[t])
        j = t - tau
        if j >= 0:
            X.append(U[j])
            YY.append(Y[t])
            idxs.append(t)
    if not X:
        return np.empty((0,U.shape[1])), np.empty((0,Y.shape[1])), np.array([], dtype=int)
    return np.vstack(X), np.vstack(YY), np.array(idxs, dtype=int)


def cv_error_arrays(X,YY,cfg):
    n = len(X)
    if n < max(8,cfg["cv_folds"]+2):
        return np.nan
    folds = max(2,min(cfg["cv_folds"],max(2,n//3)))
    idx = np.arange(n)
    splits = np.array_split(idx,folds)
    errs = []
    for te in splits:
        tr = np.setdiff1d(idx,te)
        Xtr0,Xte0 = X[tr],X[te]
        Ytr0,Yte0 = YY[tr],YY[te]
        Xtr,Xte = z_train_apply(Xtr0,Xte0)
        Ytr,Yte = z_train_apply(Ytr0,Yte0)
        pred = ridge_predict(Xtr,Ytr,Xte,cfg["ridge_lambda"])
        mse = np.mean((Yte-pred)**2)
        var = np.mean((Yte-Ytr.mean(axis=0))**2)+1e-12
        errs.append(float(np.sqrt(mse/var)))
    return float(np.mean(errs))


def cv_error_fixed(U,Y,tau,cfg):
    X,YY,_ = fixed_align(U,Y,tau)
    return cv_error_arrays(X,YY,cfg)


def delay_surface(U,Y,cfg):
    rows = []
    for tau in range(cfg["max_delay"]+1):
        rows.append(dict(delay=tau, cv_norm_rmse=cv_error_fixed(U,Y,tau,cfg)))
    return pd.DataFrame(rows)


def choose_stat_fast_slow(surf,cfg):
    s = surf.dropna()
    if s.empty:
        return -1,-1
    fast = s[s["delay"] <= cfg["fast_delay_max"]]
    slow = s[s["delay"] > cfg["fast_delay_max"]]
    if fast.empty or slow.empty:
        return -1,-1
    return int(fast.loc[fast["cv_norm_rmse"].idxmin(),"delay"]), int(slow.loc[slow["cv_norm_rmse"].idxmin(),"delay"])


def residuals_from_xy(X,YY,idx,cfg):
    if len(X) < 8:
        return idx, np.full(len(X), np.nan)
    Xz,_ = z_train_apply(X,X)
    Yz,_ = z_train_apply(YY,YY)
    pred = ridge_predict(Xz,Yz,Xz,cfg["ridge_lambda"])
    res = np.sqrt(np.mean((Yz-pred)**2,axis=1))
    return idx,res


def residuals_fixed(U,Y,tau,cfg):
    X,YY,idx = fixed_align(U,Y,tau)
    return residuals_from_xy(X,YY,idx,cfg)


def residuals_dynamic(U,Y,tau_vec,cfg):
    X,YY,idx = dynamic_align(U,Y,tau_vec)
    return residuals_from_xy(X,YY,idx,cfg)


def a_series_from_residuals(idx_f,rf,idx_s,rs):
    common = np.intersect1d(idx_f,idx_s)
    mf = {int(i):float(v) for i,v in zip(idx_f,rf)}
    ms = {int(i):float(v) for i,v in zip(idx_s,rs)}
    rows = []
    for i in common:
        ef,es = mf[int(i)],ms[int(i)]
        rows.append(dict(
            aligned_index=int(i),
            epsilon_fast=ef,
            epsilon_slow=es,
            A_raw=es-ef,
            A_norm=(es-ef)/(es+ef+1e-12),
        ))
    return pd.DataFrame(rows)


def a_fixed_fixed(U,Y,tau_fast,tau_slow,cfg):
    idx_f,rf = residuals_fixed(U,Y,tau_fast,cfg)
    idx_s,rs = residuals_fixed(U,Y,tau_slow,cfg)
    return a_series_from_residuals(idx_f,rf,idx_s,rs)


def a_fixed_dynamic(U,Y,tau_fast,tau_slow_vec,cfg):
    idx_f,rf = residuals_fixed(U,Y,tau_fast,cfg)
    idx_s,rs = residuals_dynamic(U,Y,tau_slow_vec,cfg)
    return a_series_from_residuals(idx_f,rf,idx_s,rs)


def null_fixed_fixed(U,Y,tau_fast,tau_slow,cfg,rng):
    rows = []
    n = len(U)
    if n < tau_slow + 10:
        return pd.DataFrame()
    for _ in range(cfg["null_permutations"]):
        shift = int(rng.integers(tau_slow+2, max(tau_slow+3,n-2)))
        U0 = np.roll(U, shift, axis=0)
        ts = a_fixed_fixed(U0,Y,tau_fast,tau_slow,cfg)
        if len(ts):
            rows.append(dict(null_mean_A=float(ts["A_norm"].mean()), null_abs_mean_A=float(abs(ts["A_norm"].mean())), null_mean_abs_A=float(ts["A_norm"].abs().mean())))
    return pd.DataFrame(rows)


def null_fixed_dynamic(U,Y,tau_fast,tau_slow_vec,cfg,rng):
    rows = []
    n = len(U)
    max_tau = int(np.nanmax(tau_slow_vec)) if len(tau_slow_vec) else 0
    if n < max_tau + 10:
        return pd.DataFrame()
    for _ in range(cfg["null_permutations"]):
        shift = int(rng.integers(max_tau+2, max(max_tau+3,n-2)))
        U0 = np.roll(U, shift, axis=0)
        ts = a_fixed_dynamic(U0,Y,tau_fast,tau_slow_vec,cfg)
        if len(ts):
            rows.append(dict(null_mean_A=float(ts["A_norm"].mean()), null_abs_mean_A=float(abs(ts["A_norm"].mean())), null_mean_abs_A=float(ts["A_norm"].abs().mean())))
    return pd.DataFrame(rows)


def phase_label(a,thr):
    if not np.isfinite(a) or not np.isfinite(thr):
        return "undefined"
    if a > thr:
        return "fast_or_thin_fast_dominant"
    if a < -thr:
        return "slow_or_thick_slow_dominant"
    return "undefined"


def attach_metadata(ts, gg, assay, tau_fast, tau_slow_desc, threshold):
    if ts.empty:
        return ts
    rows = []
    for idx in ts["aligned_index"].to_numpy(int):
        r = gg.iloc[idx]
        rows.append(dict(
            environment=r["environment"],
            time_step=float(r["time_step"]),
            n_components=float(r["n_components"]),
            observed_stage=str(r["observed_stage"]),
            refusion_step=float(r["refusion_step"]) if np.isfinite(r["refusion_step"]) else np.nan,
            mean_T=float(r["mean_T"]),
            sd_T=float(r["sd_T"]),
            T_heterogeneity=float(r["T_heterogeneity"]),
            T_separation=float(r["T_separation"]),
            T_delay_drive_raw=float(r["T_delay_drive_raw"]),
            T_delay_norm_global=float(r["T_delay_norm_global"]),
            tau_T_slow_dynamic=int(r["tau_T_slow_dynamic"]),
            exclude_event_window=int(r["exclude_event_window"]),
        ))
    out = pd.concat([pd.DataFrame(rows), ts.reset_index(drop=True)], axis=1)
    out["assay"] = assay
    out["tau_fast"] = int(tau_fast)
    out["tau_slow_desc"] = str(tau_slow_desc)
    out["threshold_abs_mean_A"] = threshold
    out["phase"] = [phase_label(v,threshold) for v in out["A_norm"]]
    return out


def run_assays_on_prepared(gg, cfg, rng, structure_cols=STRUCTURE_COLS, include_statistical=True, assay_suffix=""):
    U = winsorize(gg[MOTOR_COLS].to_numpy(float))
    Y = winsorize(gg[structure_cols].to_numpy(float))
    outputs = []
    nulls = []

    surf = delay_surface(U,Y,cfg) if include_statistical else pd.DataFrame()
    if include_statistical:
        tau_f,tau_s = choose_stat_fast_slow(surf,cfg)
        if tau_f >= 0 and tau_s > tau_f:
            ts0 = a_fixed_fixed(U,Y,tau_f,tau_s,cfg)
            n0 = null_fixed_fixed(U,Y,tau_f,tau_s,cfg,rng)
            thr = float(np.nanpercentile(n0["null_abs_mean_A"],95)) if len(n0) else np.nan
            outputs.append(attach_metadata(ts0,gg,"statistical_delay"+assay_suffix,tau_f,tau_s,thr))
            if len(n0):
                n0["assay"] = "statistical_delay"+assay_suffix
                nulls.append(n0)

    tau_T_fast = int(cfg["base_tau_fast_T"])
    tau_vec = gg["tau_T_slow_dynamic"].to_numpy(int)

    # Main T-dependent dynamic assay
    tsT0 = a_fixed_dynamic(U,Y,tau_T_fast,tau_vec,cfg)
    nT = null_fixed_dynamic(U,Y,tau_T_fast,tau_vec,cfg,rng)
    thrT = float(np.nanpercentile(nT["null_abs_mean_A"],95)) if len(nT) else np.nan
    outputs.append(attach_metadata(tsT0,gg,"T_dependent_dynamic_delay"+assay_suffix,tau_T_fast,"dynamic_from_T",thrT))
    if len(nT):
        nT["assay"] = "T_dependent_dynamic_delay"+assay_suffix
        nulls.append(nT)

    # Temporal shift control: preserves temporal structure but breaks alignment.
    if len(tau_vec) > 10:
        shift = max(3, len(tau_vec)//3)
        tau_shift = np.roll(tau_vec, shift)
    else:
        tau_shift = tau_vec.copy()
    tsShift0 = a_fixed_dynamic(U,Y,tau_T_fast,tau_shift,cfg)
    nShift = null_fixed_dynamic(U,Y,tau_T_fast,tau_shift,cfg,rng)
    thrShift = float(np.nanpercentile(nShift["null_abs_mean_A"],95)) if len(nShift) else np.nan
    outputs.append(attach_metadata(tsShift0,gg,"T_temporal_shift_control"+assay_suffix,tau_T_fast,"T_shifted",thrShift))
    if len(nShift):
        nShift["assay"] = "T_temporal_shift_control"+assay_suffix
        nulls.append(nShift)

    # Distribution shuffle control: preserves distribution only.
    tau_shuf = tau_vec.copy()
    rng.shuffle(tau_shuf)
    tsShuf0 = a_fixed_dynamic(U,Y,tau_T_fast,tau_shuf,cfg)
    nShuf = null_fixed_dynamic(U,Y,tau_T_fast,tau_shuf,cfg,rng)
    thrShuf = float(np.nanpercentile(nShuf["null_abs_mean_A"],95)) if len(nShuf) else np.nan
    outputs.append(attach_metadata(tsShuf0,gg,"T_distribution_shuffle_control"+assay_suffix,tau_T_fast,"T_distribution_shuffled",thrShuf))
    if len(nShuf):
        nShuf["assay"] = "T_distribution_shuffle_control"+assay_suffix
        nulls.append(nShuf)

    # Fixed median delay control.
    tau_med = int(np.clip(np.nanmedian(tau_vec), tau_T_fast+1, cfg["max_delay"]))
    tsMed0 = a_fixed_fixed(U,Y,tau_T_fast,tau_med,cfg)
    nMed = null_fixed_fixed(U,Y,tau_T_fast,tau_med,cfg,rng)
    thrMed = float(np.nanpercentile(nMed["null_abs_mean_A"],95)) if len(nMed) else np.nan
    outputs.append(attach_metadata(tsMed0,gg,"T_fixed_median_delay_control"+assay_suffix,tau_T_fast,tau_med,thrMed))
    if len(nMed):
        nMed["assay"] = "T_fixed_median_delay_control"+assay_suffix
        nulls.append(nMed)

    return surf, pd.concat(outputs, ignore_index=True), pd.concat(nulls, ignore_index=True) if nulls else pd.DataFrame()


def run_assays_one_env(g,cfg,rng,structure_cols=STRUCTURE_COLS):
    g = g.sort_values("time_step").copy().reset_index(drop=True)
    gg = g.iloc[1:].copy().reset_index(drop=True)
    surf, ts, nulls = run_assays_on_prepared(gg,cfg,rng,structure_cols,include_statistical=True,assay_suffix="")

    # Event-window excluded version: only T-dependent and controls, no statistical delay required.
    ge = gg[gg["exclude_event_window"]==0].copy().reset_index(drop=True)
    if len(ge) >= max(20, cfg["max_delay"]+8):
        surf_e, ts_e, null_e = run_assays_on_prepared(ge,cfg,rng,structure_cols,include_statistical=False,assay_suffix="_event_excluded")
        ts = pd.concat([ts,ts_e],ignore_index=True)
        nulls = pd.concat([nulls,null_e],ignore_index=True) if len(nulls) else null_e

    # Δτ=0 degeneracy controls on full data.
    U = winsorize(gg[MOTOR_COLS].to_numpy(float))
    Y = winsorize(gg[structure_cols].to_numpy(float))
    deg_rows = []
    tau_vec = gg["tau_T_slow_dynamic"].to_numpy(int)
    for tau in [0, cfg["base_tau_fast_T"], int(np.nanmedian(tau_vec))]:
        tau = int(np.clip(tau,0,cfg["max_delay"]))
        tsD = a_fixed_fixed(U,Y,tau,tau,cfg)
        deg_rows.append(dict(assay="delta_tau_0_control", tau=tau, max_abs_A=float(tsD["A_norm"].abs().max()) if len(tsD) else np.nan, mean_abs_A=float(tsD["A_norm"].abs().mean()) if len(tsD) else np.nan))
    deg = pd.DataFrame(deg_rows)

    return surf,ts,nulls,deg


def summarize_env(g, ts, deg):
    rows = []
    env = str(g["environment"].iloc[0])
    dmax = float(deg["max_abs_A"].max()) if len(deg) else np.nan
    for assay,h in ts.groupby("assay", sort=False):
        vc = h["phase"].value_counts(normalize=True).to_dict()
        mean_a = float(h["A_norm"].mean())
        thr = float(h["threshold_abs_mean_A"].iloc[0])
        if mean_a > thr:
            dom = "fast_or_thin_fast_dominant"
        elif mean_a < -thr:
            dom = "slow_or_thick_slow_dominant"
        else:
            dom = "undefined"
        if "statistical_delay" in assay:
            try:
                tau_slow_value = int(h["tau_slow_desc"].iloc[0])
            except Exception:
                tau_slow_value = np.nan
            delta_tau = tau_slow_value - int(h["tau_fast"].iloc[0]) if np.isfinite(tau_slow_value) else np.nan
        elif "fixed_median" in assay:
            tau_slow_value = int(h["tau_slow_desc"].iloc[0])
            delta_tau = tau_slow_value - int(h["tau_fast"].iloc[0])
        else:
            tau_slow_value = int(np.nanmedian(h["tau_T_slow_dynamic"]))
            delta_tau = tau_slow_value - int(h["tau_fast"].iloc[0])
        rows.append(dict(
            environment=env,
            assay=assay,
            release_components=int(g["n_components"].iloc[0]),
            max_components=int(g["n_components"].max()),
            multicomponent_windows=int((g["n_components"]>1).sum()),
            refusion_step=float(g["refusion_step"].dropna().iloc[0]) if g["refusion_step"].notna().any() else np.nan,
            final_components=int(g["n_components"].iloc[-1]),
            n_windows=int(len(h)),
            mean_T=float(g["mean_T"].mean()),
            mean_sd_T=float(g["sd_T"].mean()),
            mean_T_heterogeneity=float(g["T_heterogeneity"].mean()),
            mean_T_separation=float(g["T_separation"].mean()),
            median_tau_slow=tau_slow_value,
            tau_fast=int(h["tau_fast"].iloc[0]),
            delta_tau_median=int(delta_tau) if np.isfinite(delta_tau) else np.nan,
            mean_A=float(h["A_norm"].mean()),
            median_A=float(h["A_norm"].median()),
            mean_abs_A=float(h["A_norm"].abs().mean()),
            max_abs_A=float(h["A_norm"].abs().max()),
            threshold_abs_mean_A=thr,
            dominant_phase=dom,
            fraction_fast_or_thin_fast=float(vc.get("fast_or_thin_fast_dominant",0.0)),
            fraction_slow_or_thick_slow=float(vc.get("slow_or_thick_slow_dominant",0.0)),
            fraction_undefined=float(vc.get("undefined",0.0)),
            delta_tau0_max_abs_A=dmax,
        ))
    return pd.DataFrame(rows)


def classify(row):
    if row["delta_tau0_max_abs_A"] > 1e-10:
        return "INVALID_DEGENERACY_CHECK_FAILED"
    assay = row["assay"]
    sig = row["dominant_phase"] != "undefined"
    local = max(row["fraction_fast_or_thin_fast"], row["fraction_slow_or_thick_slow"]) >= 0.30
    if "T_dependent_dynamic_delay" in assay:
        if row["dominant_phase"] == "fast_or_thin_fast_dominant":
            return "T_DERIVED_THIN_FAST_A_SEED"
        if row["dominant_phase"] == "slow_or_thick_slow_dominant":
            return "T_DERIVED_THICK_SLOW_A_SEED"
        return "LOCAL_T_DERIVED_A_SEED" if local else "NO_CLEAR_T_DERIVED_SIGNAL"
    if "temporal_shift" in assay:
        return "TEMPORAL_SHIFT_CONTROL_SURVIVED" if sig else ("LOCAL_TEMPORAL_SHIFT_CONTROL" if local else "TEMPORAL_SHIFT_CONTROL_NOT_SIGNIFICANT")
    if "distribution_shuffle" in assay:
        return "DISTRIBUTION_SHUFFLE_CONTROL_SURVIVED" if sig else ("LOCAL_DISTRIBUTION_SHUFFLE_CONTROL" if local else "DISTRIBUTION_SHUFFLE_CONTROL_NOT_SIGNIFICANT")
    if "fixed_median" in assay:
        return "FIXED_MEDIAN_CONTROL_SURVIVED" if sig else ("LOCAL_FIXED_MEDIAN_CONTROL" if local else "FIXED_MEDIAN_CONTROL_NOT_SIGNIFICANT")
    if "statistical_delay" in assay:
        if row["dominant_phase"] == "fast_or_thin_fast_dominant":
            return "STATISTICAL_FAST_A_SEED"
        if row["dominant_phase"] == "slow_or_thick_slow_dominant":
            return "STATISTICAL_SLOW_A_SEED"
        return "LOCAL_STATISTICAL_A_SEED" if local else "NO_CLEAR_STATISTICAL_SIGNAL"
    return "UNKNOWN"


def stagewise(ts):
    rows = []
    for (env,assay,stage),g in ts.groupby(["environment","assay","observed_stage"], sort=False):
        vc = g["phase"].value_counts(normalize=True).to_dict()
        rows.append(dict(
            environment=env,
            assay=assay,
            observed_stage=stage,
            n_windows=int(len(g)),
            mean_A=float(g["A_norm"].mean()),
            mean_abs_A=float(g["A_norm"].abs().mean()),
            fraction_fast_or_thin_fast=float(vc.get("fast_or_thin_fast_dominant",0.0)),
            fraction_slow_or_thick_slow=float(vc.get("slow_or_thick_slow_dominant",0.0)),
            fraction_undefined=float(vc.get("undefined",0.0)),
            mean_T_heterogeneity=float(g["T_heterogeneity"].mean()),
        ))
    return pd.DataFrame(rows)


def refusion_locked(ts):
    x = ts.copy()
    x["relative_to_refusion"] = x["time_step"] - x["refusion_step"]
    bins = [
        ("pre_refusion_far",-10**9,-101),
        ("pre_refusion_near",-100,-1),
        ("refusion_window",-20,20),
        ("post_refusion_near",1,100),
        ("post_refusion_far",101,10**9),
    ]
    rows = []
    for (env,assay),g0 in x.groupby(["environment","assay"], sort=False):
        for label,lo,hi in bins:
            g = g0[(g0["relative_to_refusion"]>=lo)&(g0["relative_to_refusion"]<=hi)]
            if len(g)==0:
                continue
            vc = g["phase"].value_counts(normalize=True).to_dict()
            rows.append(dict(
                environment=env,
                assay=assay,
                refusion_locked_window=label,
                n_windows=int(len(g)),
                mean_A=float(g["A_norm"].mean()),
                mean_abs_A=float(g["A_norm"].abs().mean()),
                fraction_fast_or_thin_fast=float(vc.get("fast_or_thin_fast_dominant",0.0)),
                fraction_slow_or_thick_slow=float(vc.get("slow_or_thick_slow_dominant",0.0)),
                fraction_undefined=float(vc.get("undefined",0.0)),
                mean_T_heterogeneity=float(g["T_heterogeneity"].mean()),
            ))
    return pd.DataFrame(rows)


def consequence_specific(feats,cfg,rng):
    rows = []
    for env,g in feats.groupby("environment", sort=False):
        for name,cols in STRUCTURE_GROUPS.items():
            surf,ts,null,deg = run_assays_one_env(g,cfg,rng,cols)
            summ = summarize_env(g,ts,deg)
            if len(summ):
                summ["consequence_group"] = name
                rows.append(summ)
    out = pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    if len(out):
        out["signal_class"] = [classify(r) for _,r in out.iterrows()]
    return out


# ---------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------

def write_start(outdir,summary):
    def f(x,nd=3):
        try:
            if pd.isna(x):
                return ""
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    lines = []
    lines.append("# 00 START HERE — Controlled integrated A_cell / T-dependent A_Tcell results\n")
    lines.append("This is a single fresh simulation. Statistical-delay, T-dependent dynamic-delay, temporal-shift, distribution-shuffle, fixed-median, event-excluded, and Δτ=0 controls are computed on the same data.\n")
    lines.append("\n## Main controlled comparison table\n")
    lines.append("| Environment | Stat A | T A | T-shift A | T-shuffle A | T-fixed A | T-event-excl A | T null | T class | Event-excl class | Δτ=0 max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|")
    envs = list(summary["environment"].drop_duplicates())
    for env in envs:
        def get(assay):
            h = summary[(summary["environment"]==env)&(summary["assay"]==assay)]
            return h.iloc[0] if len(h) else None
        stat = get("statistical_delay")
        tdep = get("T_dependent_dynamic_delay")
        shift = get("T_temporal_shift_control")
        shuf = get("T_distribution_shuffle_control")
        fixed = get("T_fixed_median_delay_control")
        excl = get("T_dependent_dynamic_delay_event_excluded")
        if tdep is None:
            continue
        lines.append(
            f"| {env} | {f(stat.mean_A) if stat is not None else ''} | {f(tdep.mean_A)} | "
            f"{f(shift.mean_A) if shift is not None else ''} | {f(shuf.mean_A) if shuf is not None else ''} | "
            f"{f(fixed.mean_A) if fixed is not None else ''} | {f(excl.mean_A) if excl is not None else ''} | "
            f"{f(tdep.threshold_abs_mean_A)} | {tdep.signal_class} | {excl.signal_class if excl is not None else ''} | {f(tdep.delta_tau0_max_abs_A,8)} |"
        )

    lines.append("\n## Interpretation rule\n")
    lines.append("- T A surviving while T-shift/T-shuffle/fixed controls fall supports time-specific T-derived delay involvement.")
    lines.append("- T A surviving but controls also surviving means the signal is not uniquely explained by T timing.")
    lines.append("- Event-excluded survival means the effect is not only split/refusion-window driven.")
    lines.append("- Δτ=0 must be exactly zero.")
    lines.append("\n## Direct output files\n")
    for fn in [
        "01_CONTROLLED_ASSAY_SUMMARY.csv",
        "02_T_DEPENDENT_ONLY_SUMMARY.csv",
        "03_EVENT_EXCLUDED_T_SUMMARY.csv",
        "04_STAGEWISE_CONTROLLED_A.csv",
        "05_REFUSION_LOCKED_CONTROLLED_A.csv",
        "06_CONSEQUENCE_SPECIFIC_CONTROLLED_A.csv",
        "07_DELAY_ERROR_SURFACES.csv",
        "08_NULL_DISTRIBUTIONS.csv",
        "09_DELTA_TAU0_CHECK.csv",
        "10_FULL_A_TIMESERIES.csv",
        "11_CELL_MODEL_TIMESERIES.csv",
        "01_controlled_A_by_environment.png",
        "02_T_vs_controls_by_environment.png",
        "03_event_excluded_T_A.png",
        "04_T_A_timeseries.png",
        "05_refusion_locked_T_A.png",
        "06_consequence_specific_T_A.png",
        "07_component_count_over_time.png",
    ]:
        lines.append(f"- `{fn}`")
    (outdir/"00_START_HERE_CONTROLLED_A_CELL_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    (outdir/"00_OPEN_THIS_FIRST.txt").write_text("Open 00_START_HERE_CONTROLLED_A_CELL_RESULTS.md first.\n",encoding="utf-8")


def plot_all(outdir,summary,ts,ref,cons,feats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stat = summary[summary["assay"]=="statistical_delay"].copy()
    tdep = summary[summary["assay"]=="T_dependent_dynamic_delay"].copy()
    shift = summary[summary["assay"]=="T_temporal_shift_control"].copy()
    shuf = summary[summary["assay"]=="T_distribution_shuffle_control"].copy()
    fixed = summary[summary["assay"]=="T_fixed_median_delay_control"].copy()
    excl = summary[summary["assay"]=="T_dependent_dynamic_delay_event_excluded"].copy()

    merged = tdep[["environment","mean_A"]].rename(columns={"mean_A":"T_A"})
    for label,df in [("stat_A",stat),("shift_A",shift),("shuffle_A",shuf),("fixed_A",fixed)]:
        merged = merged.merge(df[["environment","mean_A"]].rename(columns={"mean_A":label}),on="environment",how="left")

    fig,ax = plt.subplots(figsize=(10,6))
    x = np.arange(len(merged))
    ax.bar(x-0.3,merged["stat_A"],width=0.2,label="statistical")
    ax.bar(x-0.1,merged["T_A"],width=0.2,label="T")
    ax.bar(x+0.1,merged["shift_A"],width=0.2,label="T-shift")
    ax.bar(x+0.3,merged["shuffle_A"],width=0.2,label="T-shuffle")
    ax.axhline(0,linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(merged["environment"],rotation=35,ha="right")
    ax.set_ylabel("Mean A")
    ax.set_title("01 Controlled A by environment")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir/"01_controlled_A_by_environment.png",dpi=180)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(10,6))
    x = np.arange(len(merged))
    ax.bar(x-0.3,merged["T_A"],width=0.2,label="T")
    ax.bar(x-0.1,merged["shift_A"],width=0.2,label="T-shift")
    ax.bar(x+0.1,merged["shuffle_A"],width=0.2,label="T-shuffle")
    ax.bar(x+0.3,merged["fixed_A"],width=0.2,label="T-fixed")
    ax.axhline(0,linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(merged["environment"],rotation=35,ha="right")
    ax.set_ylabel("Mean A")
    ax.set_title("02 T-dependent assay vs controls")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir/"02_T_vs_controls_by_environment.png",dpi=180)
    plt.close(fig)

    if len(excl):
        exm = tdep[["environment","mean_A"]].rename(columns={"mean_A":"T_A"}).merge(
            excl[["environment","mean_A"]].rename(columns={"mean_A":"T_event_excluded_A"}),on="environment",how="left"
        )
        fig,ax = plt.subplots(figsize=(10,6))
        x = np.arange(len(exm))
        ax.bar(x-0.2,exm["T_A"],width=0.4,label="T full")
        ax.bar(x+0.2,exm["T_event_excluded_A"],width=0.4,label="T event-excluded")
        ax.axhline(0,linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels(exm["environment"],rotation=35,ha="right")
        ax.set_ylabel("Mean A")
        ax.set_title("03 Event-excluded T-dependent A")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir/"03_event_excluded_T_A.png",dpi=180)
        plt.close(fig)

    fig,ax = plt.subplots(figsize=(10,6))
    tts = ts[ts["assay"]=="T_dependent_dynamic_delay"]
    for env,g in tts.groupby("environment",sort=False):
        ax.plot(g["time_step"],g["A_norm"],label=env)
    ax.axhline(0,linewidth=1)
    ax.set_xlabel("Time step"); ax.set_ylabel("T-dependent A")
    ax.set_title("04 Time-resolved T-dependent A")
    ax.legend(fontsize=8,loc="center left",bbox_to_anchor=(1.02,0.5))
    fig.tight_layout()
    fig.savefig(outdir/"04_T_A_timeseries.png",dpi=180)
    plt.close(fig)

    if len(ref):
        rr = ref[ref["assay"]=="T_dependent_dynamic_delay"]
        order = ["pre_refusion_far","pre_refusion_near","refusion_window","post_refusion_near","post_refusion_far"]
        fig,ax = plt.subplots(figsize=(10,6))
        for env,g in rr.groupby("environment",sort=False):
            vals = []
            for w in order:
                h = g[g["refusion_locked_window"]==w]
                vals.append(float(h["mean_A"].iloc[0]) if len(h) else np.nan)
            ax.plot(range(len(order)),vals,marker="o",label=env)
        ax.axhline(0,linewidth=1)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order,rotation=35,ha="right")
        ax.set_ylabel("Mean T-dependent A")
        ax.set_title("05 Refusion-locked T-dependent A")
        ax.legend(fontsize=8,loc="center left",bbox_to_anchor=(1.02,0.5))
        fig.tight_layout()
        fig.savefig(outdir/"05_refusion_locked_T_A.png",dpi=180)
        plt.close(fig)

    if len(cons):
        c = cons[cons["assay"]=="T_dependent_dynamic_delay"].copy()
        fig,ax = plt.subplots(figsize=(10,7))
        labels = c["environment"] + " / " + c["consequence_group"]
        ax.barh(labels,c["mean_A"])
        ax.axvline(0,linewidth=1)
        ax.set_xlabel("Mean T-dependent A")
        ax.set_title("06 Consequence-specific T-dependent A")
        fig.tight_layout()
        fig.savefig(outdir/"06_consequence_specific_T_A.png",dpi=180)
        plt.close(fig)

    fig,ax = plt.subplots(figsize=(10,6))
    for env,g in feats.groupby("environment",sort=False):
        ax.plot(g["time_step"],g["n_components"],label=env)
    ax.set_xlabel("Time step"); ax.set_ylabel("Component count")
    ax.set_title("07 Component count over time")
    ax.legend(fontsize=8,loc="center left",bbox_to_anchor=(1.02,0.5))
    fig.tight_layout()
    fig.savefig(outdir/"07_component_count_over_time.png",dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def run(args):
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    logger = Logger(outdir)
    try:
        cfg = make_config(args.mode,args.seed)
        (outdir/"00_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
        rng = np.random.default_rng(args.seed)

        logger.log("START controlled integrated A_cell / T-dependent assay")
        logger.log(f"CONFIG: {cfg}")

        logger.log("STEP 1/10: generating fixed 10-hole release state")
        release = initial_state(cfg,rng)
        formation_phase(release,cfg,rng,logger)

        logger.log("STEP 2/10: running six passive open-sea environments")
        dfs = []
        for i,env in enumerate(ENVIRONMENTS,1):
            logger.log(f"  environment {i}/6: {env}")
            dfs.append(simulate_environment(release,cfg,env,cfg["seed"]+1000+i*17,logger))
        raw = pd.concat(dfs,ignore_index=True)

        logger.log("STEP 3/10: deriving features, global T delay map, and event masks")
        feats = derive_features(raw,cfg)

        logger.log("STEP 4/10: computing statistical, T-dependent, and control assays")
        all_summary = []
        all_ts = []
        all_surf = []
        all_null = []
        all_deg = []
        for env,g in feats.groupby("environment",sort=False):
            logger.log(f"  assay: {env}")
            surf,ts,null,deg = run_assays_one_env(g,cfg,rng,STRUCTURE_COLS)
            surf.insert(0,"environment",env)
            deg.insert(0,"environment",env)
            if len(null):
                null.insert(0,"environment",env)
            all_surf.append(surf)
            all_deg.append(deg)
            if len(null):
                all_null.append(null)
            all_ts.append(ts)
            all_summary.append(summarize_env(g,ts,deg))

        summary = pd.concat(all_summary,ignore_index=True)
        summary["signal_class"] = [classify(r) for _,r in summary.iterrows()]
        ts_all = pd.concat(all_ts,ignore_index=True)
        surf_all = pd.concat(all_surf,ignore_index=True)
        null_all = pd.concat(all_null,ignore_index=True) if all_null else pd.DataFrame()
        deg_all = pd.concat(all_deg,ignore_index=True)

        logger.log("STEP 5/10: stagewise and refusion-locked summaries")
        stage = stagewise(ts_all)
        ref = refusion_locked(ts_all)

        logger.log("STEP 6/10: consequence-specific controlled assay")
        cons = consequence_specific(feats,cfg,rng)

        logger.log("STEP 7/10: writing CSV outputs")
        summary.to_csv(outdir/"01_CONTROLLED_ASSAY_SUMMARY.csv",index=False)
        summary[summary["assay"]=="T_dependent_dynamic_delay"].to_csv(outdir/"02_T_DEPENDENT_ONLY_SUMMARY.csv",index=False)
        summary[summary["assay"].str.contains("event_excluded", regex=False)].to_csv(outdir/"03_EVENT_EXCLUDED_T_SUMMARY.csv",index=False)
        stage.to_csv(outdir/"04_STAGEWISE_CONTROLLED_A.csv",index=False)
        ref.to_csv(outdir/"05_REFUSION_LOCKED_CONTROLLED_A.csv",index=False)
        cons.to_csv(outdir/"06_CONSEQUENCE_SPECIFIC_CONTROLLED_A.csv",index=False)
        surf_all.to_csv(outdir/"07_DELAY_ERROR_SURFACES.csv",index=False)
        null_all.to_csv(outdir/"08_NULL_DISTRIBUTIONS.csv",index=False)
        deg_all.to_csv(outdir/"09_DELTA_TAU0_CHECK.csv",index=False)
        ts_all.to_csv(outdir/"10_FULL_A_TIMESERIES.csv",index=False)
        feats.to_csv(outdir/"11_CELL_MODEL_TIMESERIES.csv",index=False)

        logger.log("STEP 8/10: generating figures")
        plot_all(outdir,summary,ts_all,ref,cons,feats)

        logger.log("STEP 9/10: writing START_HERE report")
        write_start(outdir,summary)

        logger.log("STEP 10/10: complete")
        logger.log(f"DONE: outputs saved to {outdir}")
        logger.log(f"OPEN FIRST: {outdir/'00_START_HERE_CONTROLLED_A_CELL_RESULTS.md'}")
    finally:
        logger.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["smoke","main"],default="smoke")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--outdir",required=True)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

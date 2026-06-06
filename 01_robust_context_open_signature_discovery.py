#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_robust_context_open_signature_discovery.py

Robust-context-first A_Tcell open temporal signature discovery.

This script does not rerun the simulation.

It uses known seed-robust contexts:
    patchy_resource
    flow_diverse

It then performs open post hoc discovery inside those contexts:
    A_high vs A_low within the same seed × environment.

Non-robust contexts and control assays are used only as contrasts.

The script does not predefine functional meaning.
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


MAIN_ASSAY = "T_dependent_dynamic_delay"
CONTROL_ASSAYS = [
    "T_temporal_shift_control",
    "T_distribution_shuffle_control",
    "T_fixed_median_delay_control",
    "statistical_delay",
]


class Logger:
    def __init__(self, outdir: Path):
        self.t0 = time.time()
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.fp = open(self.outdir / "00_robust_context_open_signature_discovery.log", "w", encoding="utf-8")

    def log(self, msg: str):
        line = f"[{time.time()-self.t0:9.1f}s] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self):
        self.fp.close()


def num(s):
    return pd.to_numeric(s, errors="coerce")


def corr(x, y):
    x = num(pd.Series(x))
    y = num(pd.Series(y))
    m = x.notna() & y.notna()
    if m.sum() < 8:
        return np.nan
    xv = x[m].to_numpy(float)
    yv = y[m].to_numpy(float)
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def cohen_d(x1, x0):
    x1 = num(pd.Series(x1)).dropna().to_numpy(float)
    x0 = num(pd.Series(x0)).dropna().to_numpy(float)
    if len(x1) < 3 or len(x0) < 3:
        return np.nan
    s1 = np.var(x1, ddof=1)
    s0 = np.var(x0, ddof=1)
    sp = math.sqrt(((len(x1)-1)*s1 + (len(x0)-1)*s0) / max(1, len(x1)+len(x0)-2))
    if sp < 1e-12:
        return np.nan
    return float((np.mean(x1) - np.mean(x0)) / sp)


def robust_mean(x):
    x = num(pd.Series(x)).dropna()
    if len(x) == 0:
        return np.nan
    return float(x.mean())


def sign_consistency(values):
    x = num(pd.Series(values)).dropna()
    x = x[np.abs(x) > 1e-12]
    if len(x) == 0:
        return np.nan, "none"
    pos = float((x > 0).mean())
    neg = float((x < 0).mean())
    if pos >= neg:
        return pos, "positive"
    return neg, "negative"


def find_seed_dirs(input_dir: Path) -> List[Tuple[int, Path]]:
    per = input_dir / "per_seed"
    if not per.exists():
        return []
    out = []
    for p in sorted(per.glob("seed_*")):
        if p.is_dir():
            try:
                seed = int(p.name.split("_")[-1])
            except Exception:
                continue
            out.append((seed, p))
    return out


def read_seed(seed: int, seed_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    a_path = seed_dir / "10_FULL_A_TIMESERIES.csv"
    c_path = seed_dir / "11_CELL_MODEL_TIMESERIES.csv"
    if not a_path.exists() or not c_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    a = pd.read_csv(a_path)
    c = pd.read_csv(c_path)
    a["seed"] = seed
    c["seed"] = seed
    return a, c


def merge_assay_with_cell(a: pd.DataFrame, c: pd.DataFrame, assay: str) -> pd.DataFrame:
    if a.empty or c.empty:
        return pd.DataFrame()
    if "assay" not in a.columns or "A_norm" not in a.columns:
        return pd.DataFrame()
    aa = a[a["assay"] == assay].copy()
    if aa.empty:
        return pd.DataFrame()
    base = c.drop_duplicates(["seed", "environment", "time_step"]).copy()
    m = aa.merge(base, on=["seed", "environment", "time_step"], how="left", suffixes=("", "_cell"))
    for col in base.columns:
        alt = col + "_cell"
        if alt in m.columns:
            if col not in m.columns:
                m[col] = m[alt]
            else:
                m[col] = m[col].fillna(m[alt])
    return m.sort_values(["assay", "seed", "environment", "time_step"]).reset_index(drop=True)


def assay_availability(all_a: pd.DataFrame) -> pd.DataFrame:
    if all_a.empty or "assay" not in all_a.columns:
        return pd.DataFrame()
    rows = []
    for assay, g in all_a.groupby("assay", sort=False):
        rows.append(dict(
            assay=assay,
            rows=int(len(g)),
            n_seeds=int(g["seed"].nunique()) if "seed" in g.columns else np.nan,
            n_environments=int(g["environment"].nunique()) if "environment" in g.columns else np.nan,
            has_A_norm=bool("A_norm" in g.columns),
        ))
    return pd.DataFrame(rows).sort_values("rows", ascending=False)


def select_numeric_variables(cell: pd.DataFrame, exclude_patterns: List[str], max_vars: int) -> List[str]:
    hard = {"seed", "time_step", "aligned_index"}
    text = {"environment", "observed_stage", "phase", "assay", "signal_class", "tau_slow_desc"}
    rows = []
    for c in cell.columns:
        if c in hard or c in text:
            continue
        cl = c.lower()
        if any(p in cl for p in exclude_patterns):
            continue
        if not pd.api.types.is_numeric_dtype(cell[c]):
            continue
        x = num(cell[c])
        n = int(x.notna().sum())
        sd = float(x.std(skipna=True) or 0)
        if n >= 20 and sd > 1e-12:
            completeness = float(x.notna().mean())
            # rank by observed variability and completeness, no semantic selection
            rows.append((c, completeness * np.log1p(sd), completeness, sd))
    rows = sorted(rows, key=lambda t: t[1], reverse=True)
    return [r[0] for r in rows[:max_vars]]


def add_derived_variables(df: pd.DataFrame, base_vars: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    newcols = {}
    for (assay, seed, env), g in out.groupby(["assay", "seed", "environment"], sort=False):
        idx = g.index
        for c in base_vars:
            if c not in g.columns:
                continue
            x = num(g[c])
            dx = x.diff()
            for name, values in [
                (f"d__{c}", dx),
                (f"abs_d__{c}", dx.abs()),
                (f"roll5_sd__{c}", x.rolling(window=5, min_periods=3).std()),
            ]:
                if name not in newcols:
                    newcols[name] = pd.Series(index=out.index, dtype=float)
                newcols[name].loc[idx] = values.values
    derived = []
    for name, s in newcols.items():
        if s.notna().sum() >= 20 and float(s.std(skipna=True) or 0) > 1e-12:
            out[name] = s
            derived.append(name)
    return out, derived


def add_zscores(df: pd.DataFrame, vars_to_scan: List[str]) -> pd.DataFrame:
    out = df.copy()
    for (assay, seed, env), g in out.groupby(["assay", "seed", "environment"], sort=False):
        idx = g.index
        for c in vars_to_scan:
            if c not in g.columns:
                continue
            x = num(g[c])
            sd = x.std(skipna=True)
            if pd.isna(sd) or sd < 1e-12:
                sd = 1.0
            out.loc[idx, f"z__{c}"] = (x - x.mean(skipna=True)) / sd
    return out


def context_definition(merged: pd.DataFrame, robust_envs: List[str], q_low: float, q_high: float) -> pd.DataFrame:
    rows = []
    for assay, ga in merged.groupby("assay", sort=False):
        for env, ge in ga.groupby("environment", sort=False):
            for seed, gs in ge.groupby("seed", sort=False):
                A = num(gs["A_norm"])
                if A.notna().sum() < 5:
                    continue
                rows.append(dict(
                    assay=assay,
                    seed=int(seed),
                    environment=env,
                    context="robust" if env in robust_envs else "nonrobust_contrast",
                    n_windows=int(len(gs)),
                    A_mean=float(A.mean(skipna=True)),
                    A_sd=float(A.std(skipna=True)),
                    A_q_low=float(A.quantile(q_low)),
                    A_q_high=float(A.quantile(q_high)),
                    high_n=int((A >= A.quantile(q_high)).sum()),
                    low_n=int((A <= A.quantile(q_low)).sum()),
                ))
    return pd.DataFrame(rows)


def shifted_within_group(g: pd.DataFrame, col: str, lag: int) -> pd.Series:
    if lag == 0:
        return g[col]
    return g[col].shift(-lag)


def filter_context(df: pd.DataFrame, assay: str, envs: List[str]) -> pd.DataFrame:
    h = df[df["assay"] == assay].copy()
    if envs:
        h = h[h["environment"].isin(envs)].copy()
    return h


def variable_effects_context(df: pd.DataFrame, assay: str, envs: List[str], vars_to_scan: List[str], lags: List[int], q_low: float, q_high: float, min_n: int, context_label: str) -> pd.DataFrame:
    h = filter_context(df, assay, envs)
    rows = []
    if h.empty:
        return pd.DataFrame()
    for (seed, env), g in h.groupby(["seed", "environment"], sort=False):
        g = g.sort_values("time_step").copy()
        A = num(g["A_norm"])
        if A.notna().sum() < min_n or float(A.std(skipna=True) or 0) < 1e-12:
            continue
        ql = float(A.quantile(q_low))
        qh = float(A.quantile(q_high))
        high = A >= qh
        low = A <= ql
        for c in vars_to_scan:
            if c not in g.columns:
                continue
            for lag in lags:
                y = shifted_within_group(g, c, lag)
                valid = A.notna() & y.notna()
                if int(valid.sum()) < min_n:
                    continue
                yh = y[high & y.notna()]
                yl = y[low & y.notna()]
                if len(yh) < 3 or len(yl) < 3:
                    continue
                d = cohen_d(yh, yl)
                rows.append(dict(
                    signature_type="variable_level",
                    context=context_label,
                    assay=assay,
                    seed=int(seed),
                    environment=env,
                    primary_variable=c,
                    secondary_variable="",
                    lag=int(lag),
                    window=np.nan,
                    n=int(valid.sum()),
                    high_mean=float(yh.mean()),
                    low_mean=float(yl.mean()),
                    effect=float(yh.mean() - yl.mean()),
                    cohen_d=d,
                    corr_A_y=corr(A[valid], y[valid]),
                    descriptor=f"{c} at lag {lag}",
                ))
    return pd.DataFrame(rows)


def aggregate_effects(eff: pd.DataFrame) -> pd.DataFrame:
    if eff.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["signature_type", "context", "assay", "primary_variable", "secondary_variable", "lag", "window", "descriptor"]
    for keys, g in eff.groupby(group_cols, sort=False, dropna=False):
        d = dict(zip(group_cols, keys))
        sc, direction = sign_consistency(g["effect"])
        seed_means = g.groupby("seed")["effect"].mean()
        seed_sc, seed_dir = sign_consistency(seed_means)
        env_means = g.groupby("environment")["effect"].mean()
        env_sc, env_dir = sign_consistency(env_means)
        mean_effect = robust_mean(g["effect"])
        mean_abs_effect = robust_mean(np.abs(num(g["effect"])))
        mean_d = robust_mean(g["cohen_d"]) if "cohen_d" in g.columns else np.nan
        mean_abs_d = robust_mean(np.abs(num(g["cohen_d"]))) if "cohen_d" in g.columns else np.nan
        mean_corr = robust_mean(g["corr_A_y"]) if "corr_A_y" in g.columns else np.nan
        mean_delta_abs_corr = robust_mean(g["delta_abs_corr"]) if "delta_abs_corr" in g.columns else np.nan
        base_magnitude = np.nanmax([
            abs(mean_d) if np.isfinite(mean_d) else np.nan,
            abs(mean_corr) if np.isfinite(mean_corr) else np.nan,
            abs(mean_delta_abs_corr) if np.isfinite(mean_delta_abs_corr) else np.nan,
            min(abs(mean_effect), 3.0) if np.isfinite(mean_effect) else np.nan,
        ])
        if not np.isfinite(base_magnitude):
            base_magnitude = 0.0
        score = float(np.nanmean([
            min(base_magnitude, 3.0) / 3.0,
            sc if np.isfinite(sc) else np.nan,
            seed_sc if np.isfinite(seed_sc) else np.nan,
            env_sc if np.isfinite(env_sc) else np.nan,
        ]))
        d.update(dict(
            n_seed_env=int(len(g)),
            n_seeds=int(g["seed"].nunique()),
            n_environments=int(g["environment"].nunique()),
            mean_effect=mean_effect,
            mean_abs_effect=mean_abs_effect,
            mean_cohen_d=mean_d,
            mean_abs_cohen_d=mean_abs_d,
            mean_corr_A_y=mean_corr,
            mean_delta_abs_corr=mean_delta_abs_corr,
            sign_consistency_seed_env=sc,
            dominant_direction=direction,
            seed_sign_consistency=seed_sc,
            seed_direction=seed_dir,
            environment_sign_consistency=env_sc,
            environment_direction=env_dir,
            score=score,
        ))
        rows.append(d)
    out = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out)+1))
    return out


def select_relation_variables(df: pd.DataFrame, vars_to_scan: List[str], max_vars: int) -> List[str]:
    rows = []
    for c in vars_to_scan:
        if c not in df.columns:
            continue
        x = num(df[c])
        completeness = float(x.notna().mean())
        sd = float(x.std(skipna=True) or 0)
        if completeness > 0 and sd > 1e-12:
            rows.append((c, completeness * np.log1p(sd)))
    rows = sorted(rows, key=lambda t: t[1], reverse=True)
    return [r[0] for r in rows[:max_vars]]


def relation_effects_context(df: pd.DataFrame, assay: str, envs: List[str], rel_vars: List[str], lags: List[int], q_low: float, q_high: float, min_n: int, max_pairs: int, context_label: str) -> pd.DataFrame:
    h = filter_context(df, assay, envs)
    if h.empty:
        return pd.DataFrame()
    pairs = [(x, y) for x in rel_vars for y in rel_vars if x != y]
    if max_pairs and len(pairs) > max_pairs:
        step = max(1, len(pairs) // max_pairs)
        pairs = pairs[::step][:max_pairs]
    rows = []
    for (seed, env), g in h.groupby(["seed", "environment"], sort=False):
        g = g.sort_values("time_step").copy()
        A = num(g["A_norm"])
        if A.notna().sum() < min_n or float(A.std(skipna=True) or 0) < 1e-12:
            continue
        ql = float(A.quantile(q_low))
        qh = float(A.quantile(q_high))
        high = A >= qh
        low = A <= ql
        for xvar, yvar in pairs:
            if xvar not in g.columns or yvar not in g.columns:
                continue
            x = num(g[xvar])
            for lag in lags:
                y = shifted_within_group(g, yvar, lag)
                valid = x.notna() & y.notna() & A.notna()
                if int(valid.sum()) < min_n:
                    continue
                ch = corr(x[high & valid], y[high & valid])
                cl = corr(x[low & valid], y[low & valid])
                if not np.isfinite(ch) or not np.isfinite(cl):
                    continue
                rows.append(dict(
                    signature_type="relation_pair",
                    context=context_label,
                    assay=assay,
                    seed=int(seed),
                    environment=env,
                    primary_variable=xvar,
                    secondary_variable=yvar,
                    lag=int(lag),
                    window=np.nan,
                    n=int(valid.sum()),
                    effect=float(abs(ch) - abs(cl)),
                    delta_abs_corr=float(abs(ch) - abs(cl)),
                    delta_corr=float(ch - cl),
                    corr_high_A=float(ch),
                    corr_low_A=float(cl),
                    descriptor=f"{xvar} -> {yvar} at lag {lag}",
                ))
    return pd.DataFrame(rows)


def classify_motif(pre: float, now: float, post: float) -> str:
    vals = np.array([pre, now, post], dtype=float)
    if np.any(~np.isfinite(vals)):
        return "undefined"
    amp = float(np.max(vals) - np.min(vals))
    if amp < 1e-9:
        return "flat"
    if now > pre and post > now:
        return "monotonic_rise"
    if now < pre and post < now:
        return "monotonic_fall"
    if now > pre and now > post:
        return "pulse_peak_at_A"
    if now < pre and now < post:
        return "dip_at_A"
    if pre < now and post < pre:
        return "rise_then_reversal"
    if pre > now and post > pre:
        return "fall_then_reversal"
    if pre < post and abs(now - pre) < 0.25 * amp:
        return "delayed_rise"
    if pre > post and abs(now - pre) < 0.25 * amp:
        return "delayed_fall"
    return "mixed"


def motif_effects_context(df: pd.DataFrame, assay: str, envs: List[str], vars_to_scan: List[str], window: int, q_high: float, min_events: int, context_label: str) -> pd.DataFrame:
    h = filter_context(df, assay, envs)
    if h.empty:
        return pd.DataFrame()
    rows = []
    zvars = [f"z__{c}" for c in vars_to_scan if f"z__{c}" in h.columns]
    for (seed, env), g in h.groupby(["seed", "environment"], sort=False):
        g = g.sort_values("time_step").reset_index(drop=True).copy()
        A = num(g["A_norm"])
        if A.notna().sum() < 10 or float(A.std(skipna=True) or 0) < 1e-12:
            continue
        qh = float(A.quantile(q_high))
        high_idx = list(np.where(A >= qh)[0])
        if len(high_idx) < min_events:
            continue
        for zv in zvars:
            vals = num(g[zv]).to_numpy(float)
            pre_vals, now_vals, post_vals = [], [], []
            for i in high_idx:
                p1, p2 = max(0, i-window), i
                q1, q2 = i+1, min(len(vals), i+window+1)
                if p2 > p1:
                    pre_vals.append(float(np.nanmean(vals[p1:p2])))
                if np.isfinite(vals[i]):
                    now_vals.append(float(vals[i]))
                if q2 > q1:
                    post_vals.append(float(np.nanmean(vals[q1:q2])))
            pre = robust_mean(pre_vals)
            now = robust_mean(now_vals)
            post = robust_mean(post_vals)
            var = zv.replace("z__", "", 1)
            rows.append(dict(
                signature_type="temporal_motif",
                context=context_label,
                assay=assay,
                seed=int(seed),
                environment=env,
                primary_variable=var,
                secondary_variable="",
                lag=np.nan,
                window=int(window),
                n=int(len(high_idx)),
                pre_mean_z=pre,
                at_A_mean_z=now,
                post_mean_z=post,
                effect=post - pre if np.isfinite(post) and np.isfinite(pre) else np.nan,
                motif=classify_motif(pre, now, post),
                descriptor=f"{var} motif window {window}",
            ))
    return pd.DataFrame(rows)


def aggregate_motifs(eff: pd.DataFrame) -> pd.DataFrame:
    if eff.empty:
        return pd.DataFrame()
    ag = aggregate_effects(eff)
    # Add dominant motif
    motif_rows = []
    for keys, g in eff.groupby(["signature_type", "context", "assay", "primary_variable", "secondary_variable", "lag", "window", "descriptor"], sort=False, dropna=False):
        counts = g["motif"].value_counts()
        motif_rows.append(dict(
            signature_type=keys[0],
            context=keys[1],
            assay=keys[2],
            primary_variable=keys[3],
            secondary_variable=keys[4],
            lag=keys[5],
            window=keys[6],
            descriptor=keys[7],
            dominant_motif=str(counts.index[0]) if len(counts) else "undefined",
            dominant_motif_fraction=float(counts.iloc[0] / len(g)) if len(counts) else np.nan,
        ))
    motifs = pd.DataFrame(motif_rows)
    if not motifs.empty:
        ag = ag.merge(motifs, on=["signature_type", "context", "assay", "primary_variable", "secondary_variable", "lag", "window", "descriptor"], how="left")
    return ag.sort_values("score", ascending=False).reset_index(drop=True)


def make_signature_id(df: pd.DataFrame) -> pd.Series:
    return (
        df["signature_type"].astype(str) + "||" +
        df["primary_variable"].astype(str) + "||" +
        df["secondary_variable"].fillna("").astype(str) + "||" +
        df["lag"].fillna("").astype(str) + "||" +
        df["window"].fillna("").astype(str)
    )


def contrast_table(robust: pd.DataFrame, nonrobust: pd.DataFrame, controls: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if robust.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    r = robust.copy()
    r["signature_id"] = make_signature_id(r)

    nr = nonrobust.copy()
    if not nr.empty:
        nr["signature_id"] = make_signature_id(nr)
        nr_keep = nr[[
            "signature_id", "score", "mean_effect", "seed_sign_consistency",
            "n_seeds", "n_environments", "dominant_direction"
        ]].rename(columns={
            "score": "nonrobust_score",
            "mean_effect": "nonrobust_mean_effect",
            "seed_sign_consistency": "nonrobust_seed_sign_consistency",
            "n_seeds": "nonrobust_n_seeds",
            "n_environments": "nonrobust_n_environments",
            "dominant_direction": "nonrobust_direction",
        })
    else:
        nr_keep = pd.DataFrame(columns=["signature_id"])

    ct = controls.copy()
    if not ct.empty:
        ct["signature_id"] = make_signature_id(ct)
        # Max control score per signature across assays.
        control_rows = []
        for sid, g in ct.groupby("signature_id", sort=False):
            top = g.loc[g["score"].idxmax()]
            control_rows.append(dict(
                signature_id=sid,
                control_best_assay=str(top["assay"]),
                control_max_score=float(top["score"]),
                control_score_mean=float(g["score"].mean()),
                control_seed_sign_consistency=float(top["seed_sign_consistency"]),
                control_mean_effect=float(top["mean_effect"]),
            ))
        ctrl_keep = pd.DataFrame(control_rows)
    else:
        ctrl_keep = pd.DataFrame(columns=["signature_id"])

    merged = r.merge(nr_keep, on="signature_id", how="left").merge(ctrl_keep, on="signature_id", how="left")
    merged["robust_minus_nonrobust_score"] = merged["score"] - merged["nonrobust_score"]
    merged["robust_minus_control_max_score"] = merged["score"] - merged["control_max_score"]

    nonrobust_out = nr.sort_values("score", ascending=False) if not nr.empty else pd.DataFrame()
    control_out = ct.sort_values("score", ascending=False) if not ct.empty else pd.DataFrame()
    return merged, nonrobust_out, control_out


def retained_signatures(joined: pd.DataFrame, args) -> pd.DataFrame:
    if joined.empty:
        return pd.DataFrame()
    keep = joined[
        (joined["n_seeds"] >= args.min_seed_coverage) &
        (joined["seed_sign_consistency"] >= args.min_seed_sign_consistency) &
        (joined["score"] >= args.min_score)
    ].copy()

    if keep.empty:
        return keep

    def grade(row):
        nonrobust_ok = (
            pd.isna(row.get("nonrobust_score"))
            or (row.get("robust_minus_nonrobust_score") >= args.min_specificity_margin)
            or (row.get("nonrobust_seed_sign_consistency", 0) < args.min_seed_sign_consistency)
        )
        control_ok = (
            pd.isna(row.get("control_max_score"))
            or (row.get("robust_minus_control_max_score") >= args.min_specificity_margin)
            or (row.get("control_seed_sign_consistency", 0) < args.min_seed_sign_consistency)
        )
        if nonrobust_ok and control_ok:
            return "RETAINED_ROBUST_AND_SPECIFIC"
        if nonrobust_ok:
            return "RETAINED_ROBUST_NONROBUST_WEAKER_CONTROL_COMPETITIVE"
        if control_ok:
            return "RETAINED_ROBUST_CONTROL_WEAKER_NONROBUST_COMPETITIVE"
        return "RETAINED_ROBUST_BUT_NOT_SPECIFIC"

    keep["retention_grade"] = keep.apply(grade, axis=1)
    keep["specificity_score"] = keep[["robust_minus_nonrobust_score", "robust_minus_control_max_score"]].mean(axis=1, skipna=True)
    keep = keep.sort_values(["retention_grade", "score", "specificity_score"], ascending=[True, False, False]).reset_index(drop=True)
    keep.insert(0, "retained_rank", np.arange(1, len(keep)+1))
    return keep


def signature_type_summary(retained: pd.DataFrame) -> pd.DataFrame:
    if retained.empty:
        return pd.DataFrame()
    rows = []
    for typ, g in retained.groupby("signature_type", sort=False):
        rows.append(dict(
            signature_type=typ,
            n_retained=int(len(g)),
            top_score=float(g["score"].max()),
            mean_score=float(g["score"].mean()),
            n_strict=int((g["retention_grade"] == "RETAINED_ROBUST_AND_SPECIFIC").sum()),
            top_descriptor=str(g.iloc[0]["descriptor"]),
        ))
    return pd.DataFrame(rows).sort_values("top_score", ascending=False)


def write_report(outdir: Path, ctx: pd.DataFrame, robust_var: pd.DataFrame, robust_rel: pd.DataFrame, robust_motif: pd.DataFrame, nonrobust: pd.DataFrame, controls: pd.DataFrame, retained: pd.DataFrame, args):
    def f(x, nd=4):
        try:
            if pd.isna(x):
                return ""
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    lines = []
    lines.append("# 08 DISCOVERY REPORT — robust-context-first open signature discovery\n")
    lines.append("The only primary filter is the already established robust context. No biological function is preassigned.\n")

    lines.append("## Robust context")
    lines.append(f"- Robust environments: `{args.robust_contexts}`")
    lines.append(f"- Main assay: `{MAIN_ASSAY}`")
    lines.append("- Baseline: A_low window inside the same seed × environment.")
    lines.append("- Non-robust contexts are contrast only, not baseline.\n")

    lines.append("## Retained individual signatures")
    if retained.empty:
        lines.append("No signatures passed the current retention thresholds.\n")
    else:
        lines.append("| Rank | Grade | Type | Descriptor | Score | Seeds | Direction | Nonrobust gap | Control gap |")
        lines.append("|---:|---|---|---|---:|---:|---|---:|---:|")
        for _, r in retained.head(60).iterrows():
            lines.append(
                f"| {int(r.retained_rank)} | {r.retention_grade} | {r.signature_type} | `{r.descriptor}` | "
                f"{f(r.score)} | {int(r.n_seeds)} | {r.seed_direction} | "
                f"{f(r.get('robust_minus_nonrobust_score', np.nan))} | {f(r.get('robust_minus_control_max_score', np.nan))} |"
            )

    lines.append("\n## Top robust-context variable signatures")
    if not robust_var.empty:
        lines.append("| Rank | Descriptor | Score | Seeds | Direction | Effect |")
        lines.append("|---:|---|---:|---:|---|---:|")
        for _, r in robust_var.head(25).iterrows():
            lines.append(f"| {int(r['rank'])} | `{r.descriptor}` | {f(r.score)} | {int(r.n_seeds)} | {r.seed_direction} | {f(r.mean_effect)} |")

    lines.append("\n## Top robust-context relation signatures")
    if not robust_rel.empty:
        lines.append("| Rank | Descriptor | Score | Seeds | Direction | Effect |")
        lines.append("|---:|---|---:|---:|---|---:|")
        for _, r in robust_rel.head(25).iterrows():
            lines.append(f"| {int(r['rank'])} | `{r.descriptor}` | {f(r.score)} | {int(r.n_seeds)} | {r.seed_direction} | {f(r.mean_effect)} |")

    lines.append("\n## Top robust-context motif signatures")
    if not robust_motif.empty:
        lines.append("| Rank | Descriptor | Motif | Score | Seeds | Direction | Effect |")
        lines.append("|---:|---|---|---:|---:|---|---:|")
        for _, r in robust_motif.head(25).iterrows():
            lines.append(
                f"| {int(r['rank'])} | `{r.descriptor}` | {r.get('dominant_motif', '')} | "
                f"{f(r.score)} | {int(r.n_seeds)} | {r.seed_direction} | {f(r.mean_effect)} |"
            )

    lines.append("\n## Reading rule")
    lines.append("Interpret only after checking retained grade, seed coverage, sign consistency, and contrast scores. Do not infer movement, survival, restructuring, or adaptation unless the retained table supports that interpretation.")

    (outdir / "08_DISCOVERY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_start(outdir: Path, retained: pd.DataFrame, robust_var: pd.DataFrame, robust_rel: pd.DataFrame, robust_motif: pd.DataFrame, args):
    def f(x, nd=4):
        try:
            if pd.isna(x):
                return ""
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    lines = []
    lines.append("# 00 START HERE — Robust-context-first A_Tcell open discovery results\n")
    lines.append("Question: inside seed-robust A_Tcell contexts, what state, relation, lag, or motif remains reproducible across seeds?\n")
    lines.append("\n## Fixed design")
    lines.append(f"- Robust context: `{args.robust_contexts}`")
    lines.append("- Baseline: A_high vs A_low within the same seed × environment.")
    lines.append("- Non-robust context: contrast only.")
    lines.append("- Control assays: contrast only.")
    lines.append(f"- Seed coverage threshold: `{args.min_seed_coverage}`")
    lines.append(f"- Seed sign consistency threshold: `{args.min_seed_sign_consistency}`\n")

    lines.append("## Retained signatures")
    if retained.empty:
        lines.append("No retained signatures passed current thresholds.")
    else:
        lines.append("| Rank | Grade | Type | Descriptor | Score | Seeds | Direction |")
        lines.append("|---:|---|---|---|---:|---:|---|")
        for _, r in retained.head(25).iterrows():
            lines.append(
                f"| {int(r.retained_rank)} | {r.retention_grade} | {r.signature_type} | `{r.descriptor}` | "
                f"{f(r.score)} | {int(r.n_seeds)} | {r.seed_direction} |"
            )

    lines.append("\n## Top scan snapshots")
    if not robust_var.empty:
        lines.append("\nVariable-level:")
        for _, r in robust_var.head(5).iterrows():
            lines.append(f"- `{r.descriptor}` score `{f(r.score)}`")
    if not robust_rel.empty:
        lines.append("\nRelation-pair:")
        for _, r in robust_rel.head(5).iterrows():
            lines.append(f"- `{r.descriptor}` score `{f(r.score)}`")
    if not robust_motif.empty:
        lines.append("\nTemporal motif:")
        for _, r in robust_motif.head(5).iterrows():
            motif = r.get("dominant_motif", "")
            lines.append(f"- `{r.descriptor}` motif `{motif}` score `{f(r.score)}`")

    lines.append("\n## Direct output files")
    for fn in [
        "01_ROBUST_CONTEXT_DEFINITION.csv",
        "02_ROBUST_CONTEXT_VARIABLE_SIGNATURES.csv",
        "03_ROBUST_CONTEXT_RELATION_SIGNATURES.csv",
        "04_ROBUST_CONTEXT_MOTIF_SIGNATURES.csv",
        "05_NONROBUST_CONTEXT_CONTRAST_SIGNATURES.csv",
        "06_CONTROL_ASSAY_CONTRAST_SIGNATURES.csv",
        "07_RETAINED_INDIVIDUAL_SIGNATURES.csv",
        "08_DISCOVERY_REPORT.md",
        "09_ANALYSIS_CONFIG.json",
        "10_INCLUDED_VARIABLES.csv",
        "11_ASSAY_AVAILABILITY.csv",
        "12_SIGNATURE_TYPE_SUMMARY.csv",
        "01_retained_signature_scores.png",
        "02_variable_signature_scores.png",
        "03_relation_signature_scores.png",
        "04_motif_signature_scores.png",
    ]:
        lines.append(f"- `{fn}`")

    (outdir / "00_START_HERE_ROBUST_CONTEXT_OPEN_DISCOVERY_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    (outdir / "00_OPEN_THIS_FIRST.txt").write_text("Open 00_START_HERE_ROBUST_CONTEXT_OPEN_DISCOVERY_RESULTS.md first.\n", encoding="utf-8")


def plot_outputs(outdir: Path, retained: pd.DataFrame, robust_var: pd.DataFrame, robust_rel: pd.DataFrame, robust_motif: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot_bar(df, label_col, value_col, path, title):
        if df is None or df.empty:
            return
        h = df.head(25).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(h[label_col].astype(str).str.slice(0, 90), h[value_col])
        ax.set_xlabel(value_col)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)

    if retained is not None and not retained.empty:
        plot_bar(retained, "descriptor", "score", outdir / "01_retained_signature_scores.png", "01 Retained individual signatures")
    plot_bar(robust_var, "descriptor", "score", outdir / "02_variable_signature_scores.png", "02 Robust-context variable signatures")
    plot_bar(robust_rel, "descriptor", "score", outdir / "03_relation_signature_scores.png", "03 Robust-context relation signatures")
    plot_bar(robust_motif, "descriptor", "score", outdir / "04_motif_signature_scores.png", "04 Robust-context temporal motifs")


def run(args):
    input_dir = Path(args.input_dir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    logger = Logger(outdir)

    try:
        robust_envs = [x.strip() for x in args.robust_contexts.split(",") if x.strip()]
        lags = [int(x.strip()) for x in args.lags.split(",") if x.strip()]
        relation_lags = [int(x.strip()) for x in args.relation_lags.split(",") if x.strip()]
        exclude_patterns = [x.strip().lower() for x in args.exclude_patterns.split(",") if x.strip()]

        config = dict(
            input_dir=str(input_dir),
            outdir=str(outdir),
            main_assay=MAIN_ASSAY,
            control_assays=CONTROL_ASSAYS,
            robust_contexts=robust_envs,
            q_low=args.q_low,
            q_high=args.q_high,
            lags=lags,
            relation_lags=relation_lags,
            motif_window=args.motif_window,
            max_base_variables=args.max_base_variables,
            max_relation_variables=args.max_relation_variables,
            max_relation_pairs=args.max_relation_pairs,
            min_seed_coverage=args.min_seed_coverage,
            min_seed_sign_consistency=args.min_seed_sign_consistency,
            min_score=args.min_score,
            min_specificity_margin=args.min_specificity_margin,
        )
        (outdir / "09_ANALYSIS_CONFIG.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

        logger.log("START robust-context-first A_Tcell open discovery")
        logger.log(f"input_dir={input_dir}")
        logger.log(f"outdir={outdir}")
        logger.log(f"robust_envs={robust_envs}")

        seed_dirs = find_seed_dirs(input_dir)
        if not seed_dirs:
            raise RuntimeError(f"No per_seed/seed_* folders found in {input_dir}")

        all_a = []
        all_cell = []
        for i, (seed, sd) in enumerate(seed_dirs, 1):
            logger.log(f"STEP 1/{len(seed_dirs)}: reading seed {seed}")
            a, c = read_seed(seed, sd)
            if a.empty or c.empty:
                logger.log(f"  skip seed {seed}: missing A/cell timeseries")
                continue
            all_a.append(a)
            all_cell.append(c)

        if not all_a or not all_cell:
            raise RuntimeError("No usable seed data found.")

        all_a = pd.concat(all_a, ignore_index=True)
        all_cell = pd.concat(all_cell, ignore_index=True)

        avail = assay_availability(all_a)
        avail.to_csv(outdir / "11_ASSAY_AVAILABILITY.csv", index=False)

        available_assays = [MAIN_ASSAY] + [a for a in CONTROL_ASSAYS if a in set(all_a["assay"].unique())]
        available_assays = [a for a in available_assays if a in set(all_a["assay"].unique())]
        if MAIN_ASSAY not in available_assays:
            raise RuntimeError(f"Main assay {MAIN_ASSAY} not found.")
        logger.log(f"available_assays={available_assays}")

        logger.log("STEP: selecting numeric variables")
        base_vars = select_numeric_variables(all_cell, exclude_patterns, args.max_base_variables)
        pd.DataFrame({"variable": base_vars, "source": "cell_numeric"}).to_csv(outdir / "10_INCLUDED_VARIABLES.csv", index=False)
        logger.log(f"selected base variables={len(base_vars)}")

        logger.log("STEP: merging assay/cell tables")
        merged_parts = []
        for assay in available_assays:
            logger.log(f"  merging assay={assay}")
            m = merge_assay_with_cell(all_a, all_cell, assay)
            if m.empty:
                continue
            merged_parts.append(m)
        merged = pd.concat(merged_parts, ignore_index=True)

        logger.log("STEP: adding derived variables")
        merged, derived_vars = add_derived_variables(merged, base_vars)
        scan_vars = base_vars + derived_vars
        logger.log(f"scan variables total={len(scan_vars)}")

        logger.log("STEP: adding within seed×environment z-scores")
        merged = add_zscores(merged, scan_vars)

        logger.log("STEP: context definition")
        ctx = context_definition(merged, robust_envs, args.q_low, args.q_high)
        ctx.to_csv(outdir / "01_ROBUST_CONTEXT_DEFINITION.csv", index=False)

        nonrobust_envs = sorted([e for e in merged["environment"].dropna().unique().tolist() if e not in robust_envs])
        logger.log(f"nonrobust contrast envs={nonrobust_envs}")

        # Robust context main assay scans
        logger.log("STEP: robust-context variable signatures")
        rv_eff = variable_effects_context(
            merged, MAIN_ASSAY, robust_envs, scan_vars, lags,
            args.q_low, args.q_high, args.min_n, "robust_context"
        )
        robust_var = aggregate_effects(rv_eff)
        robust_var.to_csv(outdir / "02_ROBUST_CONTEXT_VARIABLE_SIGNATURES.csv", index=False)

        logger.log("STEP: robust-context relation signatures")
        rel_vars = select_relation_variables(merged[merged["environment"].isin(robust_envs)], scan_vars, args.max_relation_variables)
        rr_eff = relation_effects_context(
            merged, MAIN_ASSAY, robust_envs, rel_vars, relation_lags,
            args.q_low, args.q_high, args.min_n, args.max_relation_pairs, "robust_context"
        )
        robust_rel = aggregate_effects(rr_eff)
        robust_rel.to_csv(outdir / "03_ROBUST_CONTEXT_RELATION_SIGNATURES.csv", index=False)

        logger.log("STEP: robust-context motif signatures")
        motif_vars = scan_vars[:args.max_motif_variables]
        rm_eff = motif_effects_context(
            merged, MAIN_ASSAY, robust_envs, motif_vars,
            args.motif_window, args.q_high, args.min_motif_events, "robust_context"
        )
        robust_motif = aggregate_motifs(rm_eff)
        robust_motif.to_csv(outdir / "04_ROBUST_CONTEXT_MOTIF_SIGNATURES.csv", index=False)

        # Nonrobust context contrast
        logger.log("STEP: nonrobust-context contrast scans")
        nv_eff = variable_effects_context(merged, MAIN_ASSAY, nonrobust_envs, scan_vars, lags, args.q_low, args.q_high, args.min_n, "nonrobust_context")
        nr_eff = relation_effects_context(merged, MAIN_ASSAY, nonrobust_envs, rel_vars, relation_lags, args.q_low, args.q_high, args.min_n, args.max_relation_pairs, "nonrobust_context")
        nm_eff = motif_effects_context(merged, MAIN_ASSAY, nonrobust_envs, motif_vars, args.motif_window, args.q_high, args.min_motif_events, "nonrobust_context")
        nonrobust_ag = pd.concat(
            [aggregate_effects(nv_eff), aggregate_effects(nr_eff), aggregate_motifs(nm_eff)],
            ignore_index=True
        )
        nonrobust_ag.to_csv(outdir / "05_NONROBUST_CONTEXT_CONTRAST_SIGNATURES.csv", index=False)

        # Control assay contrast, robust context only
        logger.log("STEP: control-assay contrast scans inside robust context")
        control_ag_parts = []
        for assay in [a for a in available_assays if a != MAIN_ASSAY]:
            logger.log(f"  control assay={assay}")
            cv_eff = variable_effects_context(merged, assay, robust_envs, scan_vars, lags, args.q_low, args.q_high, args.min_n, "robust_context_control_assay")
            cr_eff = relation_effects_context(merged, assay, robust_envs, rel_vars, relation_lags, args.q_low, args.q_high, args.min_n, args.max_relation_pairs, "robust_context_control_assay")
            cm_eff = motif_effects_context(merged, assay, robust_envs, motif_vars, args.motif_window, args.q_high, args.min_motif_events, "robust_context_control_assay")
            for ag in [aggregate_effects(cv_eff), aggregate_effects(cr_eff), aggregate_motifs(cm_eff)]:
                if not ag.empty:
                    control_ag_parts.append(ag)
        control_ag = pd.concat(control_ag_parts, ignore_index=True) if control_ag_parts else pd.DataFrame()
        control_ag.to_csv(outdir / "06_CONTROL_ASSAY_CONTRAST_SIGNATURES.csv", index=False)

        # Combine robust signatures and contrast
        logger.log("STEP: retained signature table")
        robust_all = pd.concat([robust_var, robust_rel, robust_motif], ignore_index=True)
        joined, nonrobust_out, control_out = contrast_table(robust_all, nonrobust_ag, control_ag)
        retained = retained_signatures(joined, args)
        retained.to_csv(outdir / "07_RETAINED_INDIVIDUAL_SIGNATURES.csv", index=False)

        sig_summary = signature_type_summary(retained)
        sig_summary.to_csv(outdir / "12_SIGNATURE_TYPE_SUMMARY.csv", index=False)

        logger.log("STEP: report and figures")
        write_report(outdir, ctx, robust_var, robust_rel, robust_motif, nonrobust_ag, control_ag, retained, args)
        write_start(outdir, retained, robust_var, robust_rel, robust_motif, args)
        plot_outputs(outdir, retained, robust_var, robust_rel, robust_motif)

        logger.log(f"DONE: outputs saved to {outdir}")
        logger.log(f"OPEN FIRST: {outdir / '00_START_HERE_ROBUST_CONTEXT_OPEN_DISCOVERY_RESULTS.md'}")

    finally:
        logger.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="~/Desktop/01_CELL_AGENCY_INDEX_SEED_REPLICATION/02_main")
    ap.add_argument("--outdir", default="~/Desktop/01_CELL_AGENCY_INDEX_SEED_REPLICATION/09_robust_context_open_signature_discovery")
    ap.add_argument("--robust-contexts", default="patchy_resource,flow_diverse")

    ap.add_argument("--q-low", type=float, default=0.25)
    ap.add_argument("--q-high", type=float, default=0.75)
    ap.add_argument("--lags", default="-40,-20,-10,-5,-2,-1,0,1,2,5,10,20,40")
    ap.add_argument("--relation-lags", default="0,1,2,5,10,20,40")
    ap.add_argument("--motif-window", type=int, default=10)

    ap.add_argument("--max-base-variables", type=int, default=90)
    ap.add_argument("--max-relation-variables", type=int, default=45)
    ap.add_argument("--max-relation-pairs", type=int, default=2500)
    ap.add_argument("--max-motif-variables", type=int, default=100)

    ap.add_argument("--min-n", type=int, default=18)
    ap.add_argument("--min-motif-events", type=int, default=5)

    ap.add_argument("--min-seed-coverage", type=int, default=8)
    ap.add_argument("--min-seed-sign-consistency", type=float, default=0.80)
    ap.add_argument("--min-score", type=float, default=0.55)
    ap.add_argument("--min-specificity-margin", type=float, default=0.03)

    ap.add_argument(
        "--exclude-patterns",
        default="a_norm,epsilon_fast,epsilon_slow,a_raw,threshold,tau_fast,tau_slow_desc,delta_tau0"
    )
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

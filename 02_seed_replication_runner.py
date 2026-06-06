#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_seed_replication_runner.py

Seed replication runner for the controlled A_cell / T-dependent assay.

It calls 01_cell_agency_index_integrated_controls.py for each seed, then aggregates:

- 01_CONTROLLED_ASSAY_SUMMARY.csv
- 03_EVENT_EXCLUDED_T_SUMMARY.csv
- 04_STAGEWISE_CONTROLLED_A.csv
- 05_REFUSION_LOCKED_CONTROLLED_A.csv
- 06_CONSEQUENCE_SPECIFIC_CONTROLLED_A.csv
- 09_DELTA_TAU0_CHECK.csv

The script is resume-safe:
if a per-seed folder already contains 01_CONTROLLED_ASSAY_SUMMARY.csv,
that seed is skipped unless --overwrite is used.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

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

ASSAYS = [
    "statistical_delay",
    "T_dependent_dynamic_delay",
    "T_temporal_shift_control",
    "T_distribution_shuffle_control",
    "T_fixed_median_delay_control",
    "T_dependent_dynamic_delay_event_excluded",
]


class Logger:
    def __init__(self, outdir: Path):
        self.t0 = time.time()
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.fp = open(self.outdir / "00_seed_replication.log", "a", encoding="utf-8")

    def log(self, msg: str):
        line = f"[{time.time()-self.t0:9.1f}s] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self):
        self.fp.close()


def parse_seeds(s: str) -> list[int]:
    s = s.strip()
    if not s:
        return []
    if "-" in s and "," not in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def run_one_seed(core_script: Path, seed: int, mode: str, seed_dir: Path, logger: Logger, overwrite: bool):
    done_file = seed_dir / "01_CONTROLLED_ASSAY_SUMMARY.csv"
    if done_file.exists() and not overwrite:
        logger.log(f"seed {seed}: already complete, skipping")
        return

    if overwrite and seed_dir.exists():
        import shutil
        shutil.rmtree(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", str(core_script),
        "--mode", mode,
        "--seed", str(seed),
        "--outdir", str(seed_dir),
    ]
    logger.log(f"seed {seed}: START")
    logger.log("  command: " + " ".join(cmd))
    with open(seed_dir / "00_terminal.log", "w", encoding="utf-8") as logfp:
        proc = subprocess.run(cmd, stdout=logfp, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        logger.log(f"seed {seed}: FAILED returncode={proc.returncode}")
        raise RuntimeError(f"seed {seed} failed. Check {seed_dir / '00_terminal.log'}")
    logger.log(f"seed {seed}: DONE")


def add_seed_col(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out.insert(0, "seed", seed)
    return out


def aggregate_per_seed(outdir: Path, seeds: list[int], logger: Logger):
    per_seed = outdir / "per_seed"

    tables = {
        "controlled": [],
        "event_excluded": [],
        "stagewise": [],
        "refusion": [],
        "consequence": [],
        "degeneracy": [],
    }

    for seed in seeds:
        sd = per_seed / f"seed_{seed:03d}"
        tables["controlled"].append(add_seed_col(read_csv_if_exists(sd / "01_CONTROLLED_ASSAY_SUMMARY.csv"), seed))
        tables["event_excluded"].append(add_seed_col(read_csv_if_exists(sd / "03_EVENT_EXCLUDED_T_SUMMARY.csv"), seed))
        tables["stagewise"].append(add_seed_col(read_csv_if_exists(sd / "04_STAGEWISE_CONTROLLED_A.csv"), seed))
        tables["refusion"].append(add_seed_col(read_csv_if_exists(sd / "05_REFUSION_LOCKED_CONTROLLED_A.csv"), seed))
        tables["consequence"].append(add_seed_col(read_csv_if_exists(sd / "06_CONSEQUENCE_SPECIFIC_CONTROLLED_A.csv"), seed))
        tables["degeneracy"].append(add_seed_col(read_csv_if_exists(sd / "09_DELTA_TAU0_CHECK.csv"), seed))

    combined = {}
    for name, frames in tables.items():
        frames = [f for f in frames if not f.empty]
        combined[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    combined["controlled"].to_csv(outdir / "01_ALL_SEEDS_CONTROLLED_ASSAY_SUMMARY.csv", index=False)
    combined["event_excluded"].to_csv(outdir / "02_ALL_SEEDS_EVENT_EXCLUDED_SUMMARY.csv", index=False)
    combined["stagewise"].to_csv(outdir / "03_ALL_SEEDS_STAGEWISE_SUMMARY.csv", index=False)
    combined["refusion"].to_csv(outdir / "04_ALL_SEEDS_REFUSION_LOCKED_SUMMARY.csv", index=False)
    combined["consequence"].to_csv(outdir / "05_ALL_SEEDS_CONSEQUENCE_SPECIFIC_SUMMARY.csv", index=False)
    combined["degeneracy"].to_csv(outdir / "06_ALL_SEEDS_DELTA_TAU0_CHECK.csv", index=False)

    logger.log("wrote all-seed combined CSV tables")
    return combined


def mean_sem_ci(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(float)
    n = len(x)
    if n == 0:
        return dict(n=0, mean=np.nan, sd=np.nan, sem=np.nan, ci95_low=np.nan, ci95_high=np.nan)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    sem = float(sd / np.sqrt(n)) if n > 1 else 0.0
    ci = 1.96 * sem
    return dict(n=n, mean=mean, sd=sd, sem=sem, ci95_low=mean-ci, ci95_high=mean+ci)


def summarize_by_env_assay(controlled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if controlled.empty:
        return pd.DataFrame()
    for (env, assay), g in controlled.groupby(["environment", "assay"], sort=False):
        a = mean_sem_ci(g["mean_A"])
        null = mean_sem_ci(g["threshold_abs_mean_A"])
        rows.append(dict(
            environment=env,
            assay=assay,
            n_seeds=a["n"],
            mean_A=a["mean"],
            sd_A=a["sd"],
            sem_A=a["sem"],
            ci95_low_A=a["ci95_low"],
            ci95_high_A=a["ci95_high"],
            mean_null=null["mean"],
            sd_null=null["sd"],
            mean_minus_null=float(np.nanmean(g["mean_A"] - g["threshold_abs_mean_A"])),
            fraction_seeds_A_gt_null=float(np.mean(g["mean_A"] > g["threshold_abs_mean_A"])),
            fraction_fast_or_thin_fast_mean=float(np.nanmean(g["fraction_fast_or_thin_fast"])),
            fraction_slow_or_thick_slow_mean=float(np.nanmean(g["fraction_slow_or_thick_slow"])),
            fraction_undefined_mean=float(np.nanmean(g["fraction_undefined"])),
            delta_tau0_max_abs_A_max=float(np.nanmax(g["delta_tau0_max_abs_A"])),
        ))
    return pd.DataFrame(rows)


def summarize_control_contrast(controlled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if controlled.empty:
        return pd.DataFrame()

    pivot = controlled.pivot_table(
        index=["seed", "environment"],
        columns="assay",
        values=["mean_A", "threshold_abs_mean_A"],
        aggfunc="first"
    )
    # flatten
    pivot.columns = [f"{a}__{b}" for a,b in pivot.columns]
    pivot = pivot.reset_index()

    for env, g in pivot.groupby("environment", sort=False):
        def col(name):
            return g[name] if name in g.columns else pd.Series(dtype=float)

        t = col("mean_A__T_dependent_dynamic_delay")
        shift = col("mean_A__T_temporal_shift_control")
        shuf = col("mean_A__T_distribution_shuffle_control")
        fixed = col("mean_A__T_fixed_median_delay_control")
        excl = col("mean_A__T_dependent_dynamic_delay_event_excluded")
        stat = col("mean_A__statistical_delay")
        tnull = col("threshold_abs_mean_A__T_dependent_dynamic_delay")

        for label, series in [
            ("T_minus_temporal_shift", t - shift),
            ("T_minus_distribution_shuffle", t - shuf),
            ("T_minus_fixed_median", t - fixed),
            ("T_minus_event_excluded", t - excl),
            ("T_minus_statistical", t - stat),
            ("T_minus_null", t - tnull),
        ]:
            s = mean_sem_ci(series)
            rows.append(dict(
                environment=env,
                contrast=label,
                n_seeds=s["n"],
                mean_contrast=s["mean"],
                sd_contrast=s["sd"],
                sem_contrast=s["sem"],
                ci95_low=s["ci95_low"],
                ci95_high=s["ci95_high"],
                fraction_positive=float(np.mean(pd.to_numeric(series, errors="coerce").dropna() > 0)) if len(series.dropna()) else np.nan,
            ))
    return pd.DataFrame(rows)


def summarize_decision(by_env: pd.DataFrame, contrasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if by_env.empty:
        return pd.DataFrame()

    tdep = by_env[by_env["assay"] == "T_dependent_dynamic_delay"].copy()
    for _, r in tdep.iterrows():
        env = r["environment"]
        cenv = contrasts[contrasts["environment"] == env]
        def get_contrast(name):
            h = cenv[cenv["contrast"] == name]
            if h.empty:
                return np.nan, np.nan
            return float(h["mean_contrast"].iloc[0]), float(h["fraction_positive"].iloc[0])

        t_shift, f_shift = get_contrast("T_minus_temporal_shift")
        t_shuf, f_shuf = get_contrast("T_minus_distribution_shuffle")
        t_fixed, f_fixed = get_contrast("T_minus_fixed_median")
        t_null, f_null = get_contrast("T_minus_null")

        robust = (
            r["fraction_seeds_A_gt_null"] >= 0.60 and
            f_shift >= 0.60 and
            f_shuf >= 0.60 and
            f_fixed >= 0.60 and
            r["delta_tau0_max_abs_A_max"] <= 1e-10
        )
        partial = (
            r["fraction_seeds_A_gt_null"] >= 0.50 and
            r["delta_tau0_max_abs_A_max"] <= 1e-10
        )
        if robust:
            decision = "ROBUST_T_DERIVED_DELAY_SIGNAL"
        elif partial:
            decision = "PARTIAL_T_DERIVED_DELAY_SIGNAL"
        else:
            decision = "NOT_REPLICATED"

        rows.append(dict(
            environment=env,
            decision=decision,
            n_seeds=int(r["n_seeds"]),
            mean_T_A=float(r["mean_A"]),
            mean_T_null=float(r["mean_null"]),
            mean_T_minus_null=float(r["mean_minus_null"]),
            fraction_seeds_T_A_gt_null=float(r["fraction_seeds_A_gt_null"]),
            mean_T_minus_shift=t_shift,
            fraction_T_gt_shift=f_shift,
            mean_T_minus_shuffle=t_shuf,
            fraction_T_gt_shuffle=f_shuf,
            mean_T_minus_fixed=t_fixed,
            fraction_T_gt_fixed=f_fixed,
            delta_tau0_max_abs_A_max=float(r["delta_tau0_max_abs_A_max"]),
        ))
    return pd.DataFrame(rows)


def summarize_stage_and_consequence(combined: dict, outdir: Path):
    stage = combined.get("stagewise", pd.DataFrame())
    cons = combined.get("consequence", pd.DataFrame())

    if not stage.empty:
        st = stage[stage["assay"] == "T_dependent_dynamic_delay"].copy()
        rows = []
        for (env, stage_name), g in st.groupby(["environment", "observed_stage"], sort=False):
            s = mean_sem_ci(g["mean_A"])
            rows.append(dict(
                environment=env,
                observed_stage=stage_name,
                n_seed_stage_rows=s["n"],
                mean_A=s["mean"],
                sd_A=s["sd"],
                sem_A=s["sem"],
                mean_fraction_thin_fast=float(np.nanmean(g["fraction_fast_or_thin_fast"])),
                mean_T_heterogeneity=float(np.nanmean(g["mean_T_heterogeneity"])),
            ))
        pd.DataFrame(rows).to_csv(outdir / "10_T_DEPENDENT_STAGEWISE_SEED_SUMMARY.csv", index=False)

    if not cons.empty:
        cc = cons[cons["assay"] == "T_dependent_dynamic_delay"].copy()
        rows = []
        for (env, group), g in cc.groupby(["environment", "consequence_group"], sort=False):
            s = mean_sem_ci(g["mean_A"])
            rows.append(dict(
                environment=env,
                consequence_group=group,
                n_seed_rows=s["n"],
                mean_A=s["mean"],
                sd_A=s["sd"],
                sem_A=s["sem"],
                fraction_A_gt_null=float(np.mean(g["mean_A"] > g["threshold_abs_mean_A"])),
                mean_null=float(np.nanmean(g["threshold_abs_mean_A"])),
                mean_minus_null=float(np.nanmean(g["mean_A"] - g["threshold_abs_mean_A"])),
            ))
        pd.DataFrame(rows).to_csv(outdir / "11_T_DEPENDENT_CONSEQUENCE_SEED_SUMMARY.csv", index=False)


def write_start_here(outdir: Path, decision: pd.DataFrame, by_env: pd.DataFrame, contrasts: pd.DataFrame, seeds: list[int]):
    def f(x, nd=3):
        try:
            if pd.isna(x):
                return ""
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    lines = []
    lines.append("# 00 START HERE — Seed replication results\n")
    lines.append(f"Seeds completed: `{','.join(map(str,seeds))}`\n")
    lines.append("This is a seed replication of the controlled A_cell / T-dependent A_Tcell assay.\n")
    lines.append("The observation target is unchanged across seeds: passive motion -> later structural consequences.\n")

    lines.append("\n## Main decision table\n")
    lines.append("| Environment | Decision | n | mean T A | mean null | T-null | frac A>null | T-shift | frac T>shift | T-shuffle | frac T>shuffle | T-fixed | frac T>fixed | Δτ=0 max |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in decision.iterrows():
        lines.append(
            f"| {r.environment} | {r.decision} | {int(r.n_seeds)} | {f(r.mean_T_A)} | {f(r.mean_T_null)} | "
            f"{f(r.mean_T_minus_null)} | {f(r.fraction_seeds_T_A_gt_null)} | {f(r.mean_T_minus_shift)} | "
            f"{f(r.fraction_T_gt_shift)} | {f(r.mean_T_minus_shuffle)} | {f(r.fraction_T_gt_shuffle)} | "
            f"{f(r.mean_T_minus_fixed)} | {f(r.fraction_T_gt_fixed)} | {f(r.delta_tau0_max_abs_A_max,8)} |"
        )

    lines.append("\n## Interpretation rule\n")
    lines.append("- `ROBUST_T_DERIVED_DELAY_SIGNAL`: T-dependent A exceeds null in most seeds and exceeds temporal-shift, distribution-shuffle, and fixed-median controls in most seeds.")
    lines.append("- `PARTIAL_T_DERIVED_DELAY_SIGNAL`: T-dependent A exceeds null in at least half of seeds, but one or more controls remain competitive.")
    lines.append("- `NOT_REPLICATED`: T-dependent A does not clear null across seeds.")
    lines.append("- Δτ=0 must remain exactly zero.")

    lines.append("\n## Direct output files\n")
    for fn in [
        "01_ALL_SEEDS_CONTROLLED_ASSAY_SUMMARY.csv",
        "02_ALL_SEEDS_EVENT_EXCLUDED_SUMMARY.csv",
        "03_ALL_SEEDS_STAGEWISE_SUMMARY.csv",
        "04_ALL_SEEDS_REFUSION_LOCKED_SUMMARY.csv",
        "05_ALL_SEEDS_CONSEQUENCE_SPECIFIC_SUMMARY.csv",
        "06_ALL_SEEDS_DELTA_TAU0_CHECK.csv",
        "07_SEED_SUMMARY_BY_ENV_ASSAY.csv",
        "08_SEED_CONTROL_CONTRASTS.csv",
        "09_SEED_REPLICATION_DECISION_TABLE.csv",
        "10_T_DEPENDENT_STAGEWISE_SEED_SUMMARY.csv",
        "11_T_DEPENDENT_CONSEQUENCE_SEED_SUMMARY.csv",
        "01_seed_T_A_by_environment.png",
        "02_seed_T_control_contrasts.png",
        "03_seed_fraction_A_gt_null.png",
    ]:
        lines.append(f"- `{fn}`")

    (outdir / "00_START_HERE_SEED_REPLICATION_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    (outdir / "00_OPEN_THIS_FIRST.txt").write_text("Open 00_START_HERE_SEED_REPLICATION_RESULTS.md first.\n", encoding="utf-8")


def plot_seed_results(outdir: Path, by_env: pd.DataFrame, contrasts: pd.DataFrame, all_controlled: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tdep = by_env[by_env["assay"] == "T_dependent_dynamic_delay"].copy()
    if not tdep.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(tdep["environment"], tdep["mean_A"], yerr=tdep["sem_A"])
        ax.axhline(0, linewidth=1)
        ax.set_ylabel("Mean T-dependent A across seeds")
        ax.set_title("01 Seed-replicated T-dependent A")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(outdir / "01_seed_T_A_by_environment.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(tdep["environment"], tdep["fraction_seeds_A_gt_null"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraction of seeds with T A > null")
        ax.set_title("03 Fraction of seeds clearing null")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(outdir / "03_seed_fraction_A_gt_null.png", dpi=180)
        plt.close(fig)

    if not contrasts.empty:
        selected = contrasts[contrasts["contrast"].isin([
            "T_minus_temporal_shift",
            "T_minus_distribution_shuffle",
            "T_minus_fixed_median",
            "T_minus_null",
        ])].copy()
        labels = selected["environment"] + " / " + selected["contrast"].str.replace("T_minus_", "", regex=False)
        fig, ax = plt.subplots(figsize=(10, max(6, 0.28*len(selected))))
        ax.barh(labels, selected["mean_contrast"], xerr=selected["sem_contrast"])
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Mean contrast across seeds")
        ax.set_title("02 T-dependent A minus controls")
        fig.tight_layout()
        fig.savefig(outdir / "02_seed_T_control_contrasts.png", dpi=180)
        plt.close(fig)


def run(args):
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    logger = Logger(outdir)
    try:
        seeds = parse_seeds(args.seeds)
        if not seeds:
            raise ValueError("No seeds provided.")
        (outdir / "00_seed_config.json").write_text(json.dumps({
            "mode": args.mode,
            "seeds": seeds,
            "overwrite": args.overwrite,
        }, indent=2), encoding="utf-8")

        logger.log("START seed replication")
        logger.log(f"mode={args.mode}")
        logger.log(f"seeds={seeds}")

        core_script = Path(__file__).resolve().parent / "01_cell_agency_index_integrated_controls.py"
        per_seed = outdir / "per_seed"
        per_seed.mkdir(parents=True, exist_ok=True)

        total = len(seeds)
        for i, seed in enumerate(seeds, 1):
            logger.log(f"SEED {i}/{total}: {seed}")
            run_one_seed(core_script, seed, args.mode, per_seed / f"seed_{seed:03d}", logger, args.overwrite)

        logger.log("STEP: aggregating per-seed CSV outputs")
        combined = aggregate_per_seed(outdir, seeds, logger)

        logger.log("STEP: seed-level summary by environment and assay")
        by_env = summarize_by_env_assay(combined["controlled"])
        by_env.to_csv(outdir / "07_SEED_SUMMARY_BY_ENV_ASSAY.csv", index=False)

        logger.log("STEP: control contrasts")
        contrasts = summarize_control_contrast(combined["controlled"])
        contrasts.to_csv(outdir / "08_SEED_CONTROL_CONTRASTS.csv", index=False)

        logger.log("STEP: decision table")
        decision = summarize_decision(by_env, contrasts)
        decision.to_csv(outdir / "09_SEED_REPLICATION_DECISION_TABLE.csv", index=False)

        logger.log("STEP: stagewise and consequence summaries")
        summarize_stage_and_consequence(combined, outdir)

        logger.log("STEP: figures")
        plot_seed_results(outdir, by_env, contrasts, combined["controlled"])

        logger.log("STEP: START_HERE report")
        write_start_here(outdir, decision, by_env, contrasts, seeds)

        logger.log(f"DONE: outputs saved to {outdir}")
        logger.log(f"OPEN FIRST: {outdir / '00_START_HERE_SEED_REPLICATION_RESULTS.md'}")
    finally:
        logger.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "main"], default="smoke")
    ap.add_argument("--seeds", type=str, default="0,1")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

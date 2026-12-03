#!/usr/bin/env python
"""Unified command-line interface for the cm_light stereo-EEG pipeline (Aims 1-3).

Examples
--------
    python run.py --config config/config.yaml --steps all
    python run.py --config config/config.yaml --aims 1 2 --steps stats figures --skip-3d
    python run.py --config config/config.yaml --aims 3 --steps sleep stats figures --norm wm_sd
    python run.py --config config/config.yaml --steps psd --only SUB-01 --force
"""
from __future__ import annotations

import argparse
import time

from cmlight.config import get_norm_mode, load_config, setup_logging

ALL_STEPS = ["manifest", "localize", "psd", "fit", "sleep", "stats", "figures", "brain3d"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=False, default=None, help="Path to YAML config file.")
    ap.add_argument("--aims", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3],
                    help="Subset of aims to run (default: 1 2 3).")
    ap.add_argument("--steps", nargs="+", default=["all"], choices=ALL_STEPS + ["all"],
                    help="Pipeline steps to execute in canonical order.")
    ap.add_argument("--norm", default=None, choices=["wm_sd", "channel_sd", "pooled_sd", "none"],
                    help="Override preprocessing.normalize_mode from config.")
    ap.add_argument("--skip-3d", action="store_true", help="Skip optional 3D cortical/thalamic surface maps.")
    ap.add_argument("--force", action="store_true", help="Recompute cached PSD / sleep outputs.")
    ap.add_argument("--only", default=None, help="Substring filter on rec_id (psd) or patient (sleep).")
    ap.add_argument("--n-jobs", type=int, default=None, help="Override number of parallel workers.")
    args = ap.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    if args.norm is not None:
        cfg["preprocessing"]["normalize_mode"] = args.norm
    if args.n_jobs is not None:
        cfg["n_jobs"] = args.n_jobs

    aims = tuple(sorted(set(args.aims)))
    steps = list(ALL_STEPS) if "all" in args.steps else [s for s in ALL_STEPS if s in args.steps]
    if args.skip_3d and "brain3d" in steps:
        steps.remove("brain3d")
    if 3 not in aims and "sleep" in steps:
        steps.remove("sleep")
    if not ({1, 2} & set(aims)):
        steps = [s for s in steps if s not in ("manifest", "localize", "psd", "fit")]

    print(f"cm_light | aims={list(aims)} | norm={get_norm_mode(cfg)} | steps={steps}", flush=True)
    for step in steps:
        t0 = time.time()
        print(f"\n=== step: {step} ===", flush=True)
        if step == "manifest":
            from cmlight import pipeline
            pipeline.build_manifest(cfg)
        elif step == "localize":
            from cmlight import pipeline
            pipeline.localize(cfg)
        elif step == "psd":
            from cmlight import pipeline
            pipeline.compute_psds(cfg, force=args.force, only=args.only)
        elif step == "fit":
            from cmlight import pipeline
            pipeline.fit_spectra(cfg)
        elif step == "sleep":
            from cmlight import sleep
            sleep.run_sleep_cohort(cfg, force=args.force, only=args.only)
        elif step == "stats":
            from cmlight import stats
            stats.run_all(cfg, aims=aims)
        elif step == "figures":
            from cmlight import plots
            plots.make_all(cfg, aims=aims)
        elif step == "brain3d":
            from cmlight import brain3d
            brain3d.render_all(cfg, aims=aims)
        print(f"=== {step} done in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

"""Aims 1 & 2 single-pass pipeline: manifest -> localization -> PSD + HP100 -> spectral parameterization.

Each step writes to `derivatives/` so downstream steps can be re-run independently.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import annotations as annot
from .channels import bipolar_pairs, select_depth_channels
from .config import Config, get_norm_mode
from .io import find_labels_file, read_annotations, read_edf_header, read_labels
from .localize import (
    apply_curated,
    apply_overrides,
    curated_shaft_map,
    load_atlas,
    load_curated,
    localize_contacts,
    localize_pairs,
)

log = logging.getLogger(__name__)


def _stem(p: str | Path) -> str:
    return re.sub(r"\.edf$", "", Path(p).name, flags=re.I)


def _overlap(excl, a: float, b: float) -> float:
    return sum(max(0.0, min(b, e) - max(a, s)) for s, e in excl)


def _save_excl(cfg: Config, rec_id: str, excl) -> None:
    cfg.deriv("manifest", "exclusions", f"{rec_id}.json").write_text(json.dumps(excl), encoding="utf-8")


def _load_excl(cfg: Config, rec_id: str) -> list[tuple[float, float]]:
    p = cfg.deriv("manifest", "exclusions", f"{rec_id}.json", mkdir=False)
    return [tuple(x) for x in json.loads(p.read_text(encoding="utf-8"))] if p.exists() else []


# ============================================================================= 1. manifest
def build_manifest(cfg: Config) -> pd.DataFrame:
    """Create derivatives/manifest/recordings.csv (one row per recording x state window)."""
    rows, proposals = [], []
    an_cfg, pp = cfg.get("anesthesia", {}), cfg["preprocessing"]
    spike_pat = pp["spike_pattern"] if pp.get("exclude_spike_annotations") else None

    def _exclusions(edf: Path, duration: float, rules: list[dict]):
        try:
            ann = read_annotations(edf)
        except Exception as e:  # noqa: BLE001
            log.warning("annotations unreadable for %s: %s", edf, e)
            ann = pd.DataFrame(columns=["onset", "duration", "description"])
        ann["description"] = ann["description"].astype(str)
        excl_struct = annot.exclusion_intervals(ann, duration, rules)
        excl_full = annot.exclusion_intervals(ann, duration, rules, spike_pat, pp["spike_pad"])
        return ann, excl_struct, excl_full

    # --- Aim 1: Awake recordings
    r1_root = cfg.opt_path("r1_root") or Path(".")
    cdir = cfg.opt_path("coords_labels_dir")
    for rec in cfg.get("r1_awake", {}).get("recordings", []):
        edf = Path(rec["edf"])
        if not edf.is_absolute():
            edf = r1_root / edf
        if not edf.exists():
            log.error("missing EDF %s", edf)
            continue
        labels = None
        if rec.get("labels"):
            lp = Path(rec["labels"])
            labels = lp if lp.is_absolute() else (r1_root / lp)
        else:
            labels = find_labels_file(edf)
        if labels is None and cdir is not None and (cdir / f"SEEG-{rec['patient']}.labels.csv").exists():
            labels = cdir / f"SEEG-{rec['patient']}.labels.csv"
        hdr = read_edf_header(edf)
        rec_id = f"{rec['patient']}_{_stem(edf)}"
        if cfg.deriv("manifest", "exclusions", f"{rec_id}.json", mkdir=False).exists():
            excl = _load_excl(cfg, rec_id)
        elif rec.get("kind") == "aim2_awake" and rec.get("tmax_min"):
            excl = []
        else:
            _, _, excl = _exclusions(edf, hdr["duration"], an_cfg.get("exclude_annotations", []))
        mm = cfg["r1_awake"].get("max_minutes")
        tmin = float(rec.get("tmin_min", 0.0)) * 60.0
        tmax = min(hdr["duration"], float(rec["tmax_min"]) * 60.0) if rec.get("tmax_min") else hdr["duration"]
        if mm:
            tmax = min(tmax, tmin + float(mm) * 60.0)
        _save_excl(cfg, rec_id, excl)
        rows.append(dict(
            rec_id=rec_id,
            dataset="r1_awake",
            patient=rec["patient"],
            phase=rec.get("kind", "task"),
            state=cfg["r1_awake"].get("state", "awake"),
            edf_path=str(edf),
            labels_path=str(labels) if labels else "",
            tmin=tmin,
            tmax=tmax,
            duration=hdr["duration"],
            sfreq=float(np.max(hdr["sfreq"])),
            window_method="config" if rec.get("tmax_min") else "full",
        ))

    # --- Aim 2: Anesthesia & PACU emergence recordings
    audit_path = cfg.opt_path("anesthesia_audit")
    if audit_path is not None and audit_path.exists():
        audit = pd.read_csv(audit_path)
        for _, a in audit.iterrows():
            edf = Path(a["edf_path"])
            if not edf.is_absolute() and cfg.opt_path("anesthesia_root"):
                edf = cfg.path("anesthesia_root") / edf
            if not edf.exists():
                log.error("missing EDF %s", edf)
                continue
            pat_raw = str(a["patient"]).strip()
            patient = pat_raw if pat_raw.startswith("SK-") or not pat_raw.isdigit() else f"SK-{int(pat_raw)}"
            rec_id = f"{patient}_{a['phase']}"
            hdr = read_edf_header(edf)
            ann, excl, excl_full = _exclusions(edf, hdr["duration"], an_cfg.get("exclude_annotations", []))
            if an_cfg.get("quality_scan"):
                from .preprocess import quality_scan
                names = [lbl for lbl in hdr["labels"] if re.match(r"^(CM|VS)\d+$", lbl)]
                qbad = quality_scan(edf, names, an_cfg["quality_scan"], pp["line_freq"])
                log.info("%s: quality scan flagged %.1f min", rec_id, sum(b - a_ for a_, b in qbad) / 60.0)
                excl = annot.merge_intervals(excl + qbad)
                excl_full = annot.merge_intervals(excl_full + qbad)
            _save_excl(cfg, rec_id, excl_full)
            labels = find_labels_file(edf)
            for w in annot.propose_state_windows(
                ann, hdr["duration"], a["phase"], excl, an_cfg["window_minutes"], an_cfg["awake_keywords"]
            ):
                row = dict(
                    rec_id=rec_id,
                    dataset="anesthesia",
                    patient=patient,
                    phase=a["phase"],
                    state=w["state"],
                    edf_path=str(edf),
                    labels_path=str(labels) if labels else "",
                    tmin=w["tmin"],
                    tmax=w["tmax"],
                    duration=hdr["duration"],
                    sfreq=float(np.max(hdr["sfreq"])),
                    window_method=w["method"],
                )
                rows.append(row)
                proposals.append({
                    **row,
                    "tmin_min": w["tmin"] / 60.0,
                    "tmax_min": w["tmax"] / 60.0,
                    "excluded_min_in_window": _overlap(excl, w["tmin"], w["tmax"]) / 60.0,
                    "spike_excluded_min": (
                        _overlap(excl_full, w["tmin"], w["tmax"]) - _overlap(excl, w["tmin"], w["tmax"])
                    ) / 60.0,
                })
    elif audit_path is not None:
        log.warning("anesthesia audit not found: %s", audit_path)

    man = pd.DataFrame(rows)
    ov_path = cfg.opt_path("state_windows_override")
    if ov_path is not None and ov_path.exists() and not man.empty:
        ov = pd.read_csv(ov_path)
        for _, o in ov.iterrows():
            m = (man["rec_id"] == o["rec_id"]) & (man["state"] == o["state"])
            if m.any():
                man.loc[m, ["tmin", "tmax", "window_method"]] = [o["tmin_min"] * 60.0, o["tmax_min"] * 60.0, "manual"]
            else:
                base = man[man["rec_id"] == o["rec_id"]]
                if len(base):
                    new_row = base.iloc[0].to_dict()
                    new_row.update(state=o["state"], tmin=o["tmin_min"] * 60.0, tmax=o["tmax_min"] * 60.0, window_method="manual")
                    man = pd.concat([man, pd.DataFrame([new_row])], ignore_index=True)
        log.info("applied %d manual state windows from %s", len(ov), ov_path)

    man.to_csv(cfg.deriv("manifest", "recordings.csv"), index=False)
    pd.DataFrame(proposals).to_csv(cfg.deriv("manifest", "state_windows_proposed.csv"), index=False)
    log.info("manifest: %d segments from %d recordings", len(man), man["rec_id"].nunique() if len(man) else 0)
    return man


# ============================================================================= 2. localization
def _xyz_table(lab: pd.DataFrame) -> pd.DataFrame:
    t = lab.assign(key=lab["label"].astype(str).str.replace(" ", ""))
    t[["x", "y", "z"]] = t[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    return t.dropna(subset=["x", "y", "z"]).drop_duplicates("key").set_index("key")[["x", "y", "z"]]


def _attach_coords(
    cfg: Config,
    r,
    ch: pd.DataFrame,
    lab: pd.DataFrame | None,
    curated: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ch = ch.copy()
    ch[["x", "y", "z"]] = np.nan
    ch["coord_source"] = ""
    is_anes = r["dataset"] == "anesthesia"
    shaft_map = dict(curated_shaft_map(curated, r["patient"])) if (is_anes and curated is not None) else {}
    src = cfg.get("anesthesia", {}).get("coords_from", {}).get(r["patient"]) if is_anes else None
    if src:
        shaft_map.update(src.get("prefix_map", {}))
    keys = [f"{shaft_map.get(s, s)}{n}" for s, n in zip(ch["shaft"], ch["number"])]

    def _fill(table: pd.DataFrame, lookup_keys, tag: str):
        for i, k in zip(ch.index, lookup_keys):
            if ch.loc[i, ["x", "y", "z"]].isna().any() and k in table.index:
                ch.loc[i, ["x", "y", "z"]] = table.loc[k].values.astype(float)
                ch.loc[i, "coord_source"] = tag

    if lab is not None and not is_anes:
        _fill(_xyz_table(lab), ch["contact"], "recording_labels")
    cdir = cfg.opt_path("coords_labels_dir")
    if cdir is not None:
        f = cdir / f"SEEG-{r['patient']}.labels.csv"
        if f.exists():
            _fill(_xyz_table(read_labels(f)), keys if is_anes else ch["contact"], "coords_labels_dir")
    if src:
        r1_root = cfg.opt_path("r1_root") or Path(".")
        lbl_p = Path(src["labels"])
        lbl_p = lbl_p if lbl_p.is_absolute() else (r1_root / lbl_p)
        if lbl_p.exists():
            _fill(_xyz_table(read_labels(lbl_p)), keys, "coords_from")
    return ch


def localize(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    man = pd.read_csv(cfg.deriv("manifest", "recordings.csv")).drop_duplicates("rec_id")
    atlas = load_atlas(str(cfg.path("atlas_nii")), str(cfg.path("atlas_labels")))
    loc_cfg = cfg["localization"]
    rule = cfg.get("anesthesia", {}).get("rule_based_target_contacts", [1, 2])
    curated = load_curated(cfg.opt_path("curated_cm"), cfg.opt_path("curated_vs"))
    all_c, all_p = [], []
    for _, r in man.iterrows():
        hdr = read_edf_header(r["edf_path"])
        lab = read_labels(r["labels_path"]) if isinstance(r["labels_path"], str) and r["labels_path"] else None
        ch = select_depth_channels(hdr["labels"], lab)
        if r["dataset"] == "anesthesia":
            ch = ch[ch["shaft"].isin(["CM", "VS"])].reset_index(drop=True)
        ch = _attach_coords(cfg, r, ch, lab, curated)
        c = localize_contacts(ch, atlas, loc_cfg, rule)
        c = apply_curated(c, curated, r["patient"], canonical=(r["dataset"] == "anesthesia"))
        c.insert(0, "rec_id", r["rec_id"])
        c.insert(1, "patient", r["patient"])
        c.insert(2, "dataset", r["dataset"])
        p = localize_pairs(bipolar_pairs(ch), c, atlas, loc_cfg)
        cur_shafts = set(curated.loc[curated["patient"] == r["patient"], "shaft"])
        p["on_target_shaft"] = (p["target"].isin(["CM", "VS"]) | p["shaft"].isin(cur_shafts)) if len(p) else []
        p.insert(0, "rec_id", r["rec_id"])
        p.insert(1, "patient", r["patient"])
        p.insert(2, "dataset", r["dataset"])
        all_c.append(c)
        all_p.append(p)

    ov_path = cfg.opt_path("region_override")
    contacts = apply_overrides(pd.concat(all_c, ignore_index=True), ov_path, "contact")
    pairs = apply_overrides(pd.concat(all_p, ignore_index=True), ov_path, "pair")
    contacts.to_csv(cfg.deriv("localization", "contacts.csv"), index=False)
    pairs.to_csv(cfg.deriv("localization", "pairs.csv"), index=False)
    pairs.groupby(["dataset", "patient", "region"]).size().unstack(fill_value=0).to_csv(
        cfg.deriv("localization", "region_counts.csv")
    )
    log.info("localized %d contacts, %d pairs", len(contacts), len(pairs))
    return contacts, pairs


# ============================================================================= 3. PSD + 100 Hz HP RMS
def _psd_one(cfg: Config, seg: dict, contacts: pd.DataFrame, pairs: pd.DataFrame, force: bool) -> dict:
    from .preprocess import process_segment

    out = cfg.deriv("psd", f"{seg['rec_id']}__{seg['state']}.npz")
    if out.exists() and not force:
        return {"rec_id": seg["rec_id"], "state": seg["state"], "status": "cached"}
    ch = contacts[contacts["rec_id"] == seg["rec_id"]]
    pr = pairs[pairs["rec_id"] == seg["rec_id"]]
    if ch.empty or pr.empty:
        return {"rec_id": seg["rec_id"], "state": seg["state"], "status": "no_pairs"}

    pair_cols = [c for c in ("pair", "contact_a", "contact_b", "region") if c in pr.columns]
    res = process_segment(
        seg["edf_path"],
        ch[["edf_name", "contact", "valid"]],
        pr[pair_cols],
        seg["tmin"],
        seg["tmax"],
        _load_excl(cfg, seg["rec_id"]),
        cfg["preprocessing"],
        cfg["spectral"],
    )
    np.savez_compressed(
        out,
        freqs=res["freqs"],
        psd=res["psd"],
        n_epochs=np.asarray(res["n_epochs"], int),
        pairs=res["pairs"]["pair"].to_numpy(dtype=str),
        pair_bad_contact=res["pairs"]["pair_bad_contact"].to_numpy(dtype=bool),
        rms_hp100=np.asarray(res["rms_hp100"], float),
        rms_hp100_uv=np.asarray(res["rms_hp100_uv"], float),
        sd_uv=np.asarray(res["sd_uv"], float),
        wm_sd_uv=np.asarray(res["wm_sd_uv"], float),
    )
    res["bad_channels"].to_csv(out.with_suffix(".badchannels.csv"), index=False)
    status = "ok"
    if get_norm_mode(cfg) == "wm_sd" and not np.isfinite(res["wm_sd_uv"]):
        status = "no_mni_wm"
        log.warning("%s (%s): no QC-passing MNI WM pairs; excluded under wm_sd mode", seg["rec_id"], seg["state"])
    qc = {**res["qc"], "rec_id": seg["rec_id"], "state": seg["state"], "status": status, "tmin": seg["tmin"], "tmax": seg["tmax"]}
    out.with_suffix(".qc.json").write_text(json.dumps(qc, default=float), encoding="utf-8")
    return qc


def compute_psds(cfg: Config, force: bool = False, only: str | None = None) -> pd.DataFrame:
    from joblib import Parallel, delayed

    man = pd.read_csv(cfg.deriv("manifest", "recordings.csv"))
    if only:
        man = man[man["rec_id"].str.contains(only)]
    contacts = pd.read_csv(cfg.deriv("localization", "contacts.csv"))
    pairs = pd.read_csv(cfg.deriv("localization", "pairs.csv"))
    res = Parallel(n_jobs=cfg.get("n_jobs", 1), verbose=5)(
        delayed(_psd_one)(cfg, s, contacts, pairs, force) for s in man.to_dict("records")
    )
    qc = pd.DataFrame(res)
    qc.to_csv(cfg.deriv("psd", "qc_summary.csv"), index=False)
    return qc


# ============================================================================= 4. spectral parameterization
def fit_spectra(cfg: Config) -> pd.DataFrame:
    from .spectral import fit_spectrum

    sp = cfg["spectral"]
    man = pd.read_csv(cfg.deriv("manifest", "recordings.csv"))
    pairs = pd.read_csv(cfg.deriv("localization", "pairs.csv"))
    rows = []
    for _, seg in man.iterrows():
        f = cfg.deriv("psd", f"{seg['rec_id']}__{seg['state']}.npz", mkdir=False)
        if not f.exists():
            log.warning("missing PSD %s", f.name)
            continue
        d = dict(np.load(f, allow_pickle=False))
        pair_names = np.asarray(d["pairs"], dtype=str)
        pair_bad = np.asarray(d["pair_bad_contact"], dtype=bool)
        freqs, psd = d["freqs"], d["psd"]
        hp_norm = d["rms_hp100"] if "rms_hp100" in d else np.full(len(pair_names), np.nan)
        hp_uv = d["rms_hp100_uv"] if "rms_hp100_uv" in d else np.full(len(pair_names), np.nan)
        wm_sd = float(d["wm_sd_uv"]) if "wm_sd_uv" in d else np.nan
        models: dict[str, list] = {"log_power": [], "aperiodic": [], "periodic": []}
        f_fit = None
        for i, pname in enumerate(pair_names):
            m, model = fit_spectrum(freqs, psd[i], sp)
            m.update(
                rec_id=seg["rec_id"],
                state=seg["state"],
                pair=str(pname),
                n_epochs=int(d["n_epochs"][i]),
                pair_bad_contact=bool(pair_bad[i]),
                rms_hp100=float(hp_norm[i]),
                rms_hp100_uv=float(hp_uv[i]),
                wm_sd_uv=wm_sd,
            )
            rows.append(m)
            if model is not None:
                f_fit = model["freqs"]
                for k in models:
                    models[k].append(model[k])
            else:
                for k in models:
                    models[k].append(None)
        if f_fit is not None:
            arr = {
                k: np.stack([v if v is not None else np.full(len(f_fit), np.nan) for v in vals])
                for k, vals in models.items()
            }
            np.savez_compressed(
                cfg.deriv("specparam", f"{seg['rec_id']}__{seg['state']}_model.npz"),
                freqs=f_fit,
                pairs=pair_names,
                **arr,
            )

    met = pd.DataFrame(rows)
    keep = [
        "rec_id", "pair", "patient", "dataset", "shaft", "number_a", "target",
        "region", "atlas_label", "atlas_dist", "x", "y", "z", "loc_source", "on_target_shaft",
    ]
    met = met.merge(pairs[[k for k in keep if k in pairs]], on=["rec_id", "pair"], how="left")
    met = met.merge(man.drop_duplicates("rec_id")[["rec_id", "phase"]], on="rec_id", how="left")
    met["qc_ok"] = (
        met["fit_ok"].astype(bool)
        & (met["r2"] >= sp["min_r2"])
        & (met["n_epochs"] >= sp["min_epochs"])
        & ~met["pair_bad_contact"].astype(bool)
    )
    if get_norm_mode(cfg) == "wm_sd":
        met["qc_ok"] &= np.isfinite(met["wm_sd_uv"]) & (met["wm_sd_uv"] > 0)
    met.to_csv(cfg.deriv("specparam", "metrics.csv"), index=False)
    log.info("specparam: %d spectra, %d pass QC", len(met), int(met["qc_ok"].sum()))
    return met

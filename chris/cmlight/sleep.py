"""Aim 3 single-pass overnight sleep pipeline (YASA staging, artifact QC, WM-SD/pooled-SD norm, FOOOF & 100 Hz HP RMS).

Reads patient definitions from a YAML cohort manifest (`paths.sleep_cohort`) instead of hardcoded paths.
"""
from __future__ import annotations

import gc
import logging
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import signal

from .channels import bipolar_pairs, select_depth_channels
from .config import Config, get_norm_mode
from .io import load_edf_fast_arrays, normalize_label, read_edf_header, read_labels
from .localize import load_atlas, localize_contacts, localize_pairs
from .spectral import fit_spectrum

log = logging.getLogger(__name__)

REGION_ORDER = ["CM", "Frontal", "Parietal", "Temporal", "Occipital", "Insula", "Cingulate"]
ALL_STAGES = ("WAKE", "N1", "N2", "N3", "REM")
BASE_STAGES = ("WAKE", "N2", "N3", "REM")


def _harmonic_mask(freqs: np.ndarray, line_freq: float = 60.0, half_width: float = 2.0) -> np.ndarray:
    keep = np.ones_like(freqs, dtype=bool)
    for h in np.arange(line_freq, freqs.max() + 1.0, line_freq):
        keep &= np.abs(freqs - h) > half_width
    return keep


def _band_variance(freqs: np.ndarray, psd_ep: np.ndarray, f_lo: float, f_hi: float, nh: np.ndarray) -> np.ndarray:
    df = float(np.median(np.diff(freqs)))
    in_b = (freqs >= f_lo) & (freqs <= f_hi)
    cl_b = in_b & nh
    scale = float(in_b.sum()) / float(cl_b.sum()) if cl_b.sum() > 0 else 1.0
    return psd_ep[:, cl_b].sum(axis=-1) * df * scale


def _resample_epochs(epochs: np.ndarray, orig_sfreq: float, target_sfreq: float = 256.0) -> np.ndarray:
    if abs(orig_sfreq - target_sfreq) < 1e-3:
        return epochs
    frac = Fraction(target_sfreq / orig_sfreq).limit_denominator(1000)
    return signal.resample_poly(epochs, frac.numerator, frac.denominator, axis=-1)


def _resolve_edf(pinfo: dict) -> Path:
    if "edf" in pinfo and pinfo["edf"]:
        p = Path(pinfo["edf"])
        if not p.exists() and p.parent.exists():
            hits = sorted(p.parent.rglob(p.name))
            if hits:
                return hits[0]
        return p
    folder = Path(pinfo["edf_dir"])
    matches = sorted(folder.glob("*.EDF")) + sorted(folder.glob("*.edf"))
    if not matches:
        raise FileNotFoundError(f"No EDF found in {folder}")
    return matches[0]


def _resolve_wm_pairs(patient: str, pinfo: dict, cfg: Config, loc_pairs: pd.DataFrame | None) -> list[tuple[str, str]]:
    """Find MNI-verified WM bipolar pairs for a sleep subject from localization/pairs.csv or patient labels."""
    if loc_pairs is not None and not loc_pairs.empty:
        sub = loc_pairs[(loc_pairs["patient"] == patient) & (loc_pairs["region"] == "WM")]
        if not sub.empty:
            return list(dict.fromkeys(zip(sub["contact_a"].astype(str), sub["contact_b"].astype(str))))

    lbl_path = pinfo.get("labels")
    if not lbl_path:
        cdir = cfg.opt_path("coords_labels_dir")
        if cdir is not None and (cdir / f"SEEG-{patient}.labels.csv").exists():
            lbl_path = str(cdir / f"SEEG-{patient}.labels.csv")
    if not lbl_path or not Path(lbl_path).exists():
        return []

    lab = read_labels(lbl_path)
    lab = lab.dropna(subset=["x", "y", "z"]).copy()
    if lab.empty:
        return []
    ch = select_depth_channels(lab["label"].tolist(), lab)
    if ch.empty:
        return []
    xyz = lab.assign(key=lab["label"].map(normalize_label)).drop_duplicates("key").set_index("key")[["x", "y", "z"]]
    ch = ch.merge(xyz, left_on="contact", right_index=True, how="left").dropna(subset=["x", "y", "z"])
    if ch.empty:
        return []
    atlas = load_atlas(str(cfg.path("atlas_nii")), str(cfg.path("atlas_labels")))
    cdf = localize_contacts(ch, atlas, cfg["localization"], rule_contacts=[1, 2])
    bp = bipolar_pairs(cdf)
    if bp.empty:
        return []
    pdf = localize_pairs(bp, cdf, atlas, cfg["localization"])
    wm = pdf[pdf["region"] == "WM"]
    return list(zip(wm["contact_a"].astype(str), wm["contact_b"].astype(str)))


def _stage_and_mask_stim(
    patient: str,
    pinfo: dict,
    edf_path: Path,
    extracted: np.ndarray,
    ch_map: dict[str, int],
    sfreq: float,
    cache_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    hyp_cache = (cache_dir / f"{patient}_hypno.npz") if cache_dir is not None else None
    if hyp_cache is not None and hyp_cache.exists():
        z = np.load(hyp_cache, allow_pickle=False)
        return z["hypno"], z["is_stim"]

    import mne
    import yasa

    stim_times_s = np.array([])
    trig_path = Path(pinfo["trig"]) if pinfo.get("trig") else edf_path.with_suffix(".trig_indep.csv")
    if trig_path.exists():
        trig_df = pd.read_csv(trig_path)
        if "idx" in trig_df.columns and len(trig_df):
            stim_times_s = np.unique(trig_df["idx"].to_numpy(dtype=float)) / sfreq

    scalp_present = [c for c in pinfo.get("scalp", []) if c in ch_map]
    if not scalp_present:
        raise ValueError(f"{patient}: no scalp channels found for YASA sleep staging")
    eeg_target = pinfo.get("eeg_name", scalp_present[0])
    if eeg_target not in scalp_present:
        eeg_target = scalp_present[0]

    scalp_info = mne.create_info(scalp_present, sfreq, ch_types=["eeg"] * len(scalp_present))
    raw_scalp = mne.io.RawArray(extracted[[ch_map[c] for c in scalp_present]], scalp_info, verbose="error")
    raw_scalp.resample(100.0, verbose="error")
    if len(scalp_present) >= 2:
        raw_scalp.set_eeg_reference(ref_channels="average", verbose="error")
    hypno = yasa.SleepStaging(raw_scalp, eeg_name=eeg_target).predict()
    hypno_s = np.asarray(hypno.hypno if hasattr(hypno, "hypno") else hypno).astype(str)
    del raw_scalp

    centers = np.arange(len(hypno_s)) * 30.0 + 15.0
    is_stim = np.zeros(len(hypno_s), dtype=bool)
    for st_t in stim_times_s:
        is_stim |= np.abs(centers - st_t) < 20.0

    if hyp_cache is not None:
        hyp_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(hyp_cache, hypno=hypno_s, is_stim=is_stim, sfreq=np.array([sfreq]))
    return hypno_s, is_stim


def _compute_hp100_epoch_rms(
    notch64: np.ndarray,
    sfreq: float,
    starts_arr: np.ndarray,
    off_arr: np.ndarray,
    pp: dict,
) -> np.ndarray:
    import mne

    n_ep = len(starts_arr)
    if n_ep == 0 or sfreq < float(pp.get("hp100_min_sfreq", 1024.0)):
        return np.full(n_ep, np.nan, dtype=np.float32)
    l_freq = float(pp.get("hp100_l_freq", 100.0))
    h_freq = min(float(pp.get("hp100_h_freq", 450.0)), float(sfreq / 2.0 - 1.0))
    hp = mne.filter.filter_data(notch64, sfreq, l_freq=l_freq, h_freq=h_freq, verbose="error", n_jobs=1)
    out = np.empty(n_ep, dtype=np.float32)
    for b0 in range(0, n_ep, 1024):
        seg = hp[starts_arr[b0 : b0 + 1024, None] + off_arr]
        out[b0 : b0 + len(seg)] = np.sqrt(np.mean(seg**2, axis=-1)).astype(np.float32)
    del hp
    return out


def _compute_wm_sd_overnight(
    extracted: np.ndarray,
    wm_pairs_idx: list[tuple[int, int]],
    sfreq: float,
    hypno_s: np.ndarray,
    is_stim: np.ndarray,
    pp: dict,
) -> float:
    """Compute overnight recording-level median clean broadband SD (uV) across MNI WM bipolar pairs."""
    import mne

    if not wm_pairs_idx:
        return np.nan
    target_fs = float(pp.get("resample_sfreq", 256.0))
    decim = max(1, int(round(sfreq / target_fs)))
    fs = sfreq / decim
    n_samples_ds = int(np.ceil(extracted.shape[1] / decim))
    ep_len = float(pp.get("epoch_len", 4.0))
    samples_per_ep = int(round(ep_len * fs))

    stage_set = set(ALL_STAGES)
    starts, stages_ep = [], []
    for ep_idx, st in enumerate(hypno_s):
        if is_stim[ep_idx] or st not in stage_set:
            continue
        t0_s = ep_idx * 30.0
        for sub in range(7):
            s0 = int(round((t0_s + sub * ep_len) * fs))
            if s0 + samples_per_ep <= n_samples_ds:
                starts.append(s0)
                stages_ep.append(st)
    if not starts:
        return np.nan

    starts_arr = np.asarray(starts, dtype=np.int64)
    ep_stages = np.asarray(stages_ep)
    off_arr = np.arange(samples_per_ep, dtype=np.int64)[None, :]
    n_ep, n_pairs = len(starts_arr), len(wm_pairs_idx)
    harmonics = np.arange(pp["line_freq"], fs / 2.0 - 1.0, pp["line_freq"])
    sd_ep = np.empty((n_ep, n_pairs), dtype=np.float32)
    ptp_ep = np.empty((n_ep, n_pairs), dtype=np.float32)

    for k, (i1, i2) in enumerate(wm_pairs_idx):
        sig64 = (extracted[i1].astype(np.float64) - extracted[i2].astype(np.float64)) * 1e6
        if decim > 1:
            sig64 = signal.resample_poly(sig64, 1, decim)
        if len(harmonics):
            sig64 = mne.filter.notch_filter(sig64, fs, harmonics, verbose="error", n_jobs=1)
        sig32 = mne.filter.filter_data(sig64, fs, l_freq=pp["highpass"], h_freq=None, verbose="error", n_jobs=1).astype(np.float32)
        del sig64
        for b0 in range(0, n_ep, 2048):
            seg = sig32[starts_arr[b0 : b0 + 2048, None] + off_arr]
            sd_ep[b0 : b0 + len(seg), k] = seg.std(axis=-1)
            ptp_ep[b0 : b0 + len(seg), k] = np.ptp(seg, axis=-1)
        del sig32

    valid = (sd_ep >= 0.1) & (ptp_ep <= 1500.0)
    base_mask = np.isin(ep_stages, BASE_STAGES)
    for k in range(n_pairs):
        v = valid[:, k] & base_mask
        if v.sum() < 10:
            v = valid[:, k]
        if v.sum() >= 10:
            med = np.median(ptp_ep[v, k])
            mad = 1.4826 * np.median(np.abs(ptp_ep[v, k] - med))
            valid[:, k] &= ptp_ep[:, k] <= (med + (pp["ptp_mad_k"] + 2.0) * max(mad, 1e-12))
    valid[(1.0 - valid.mean(axis=1)) > pp["max_bad_channel_frac"], :] = False

    max_wm_uv = float(pp.get("wm_max_sd_uv", 500.0))
    pair_sds = []
    for k in range(n_pairs):
        v = valid[:, k]
        if int(v.sum()) >= 15:
            p_sd = float(np.sqrt(np.mean(sd_ep[v, k].astype(np.float64) ** 2)))
            if np.isfinite(p_sd) and 0.1 < p_sd < max_wm_uv:
                pair_sds.append(p_sd)
    return float(np.median(pair_sds)) if pair_sds else np.nan


def process_patient_sleep(
    patient: str,
    pinfo: dict,
    cfg: Config,
    wm_pairs: list[tuple[str, str]] | None = None,
    cache_dir: Path | None = None,
) -> list[dict]:
    """Single-pass overnight sleep extraction for one subject across WAKE, N1, N2, N3, and REM."""
    import mne

    t0 = time.time()
    pp, sp = cfg["preprocessing"], cfg["spectral"]
    mode = get_norm_mode(cfg)
    edf_path = _resolve_edf(pinfo)
    if not edf_path.exists():
        log.error("%s: sleep EDF not found at %s", patient, edf_path)
        return []

    hdr = read_edf_header(edf_path)
    norm_to_edf = {normalize_label(lbl).upper(): lbl for lbl in hdr["labels"]}
    wm_edf_pairs: list[tuple[str, str]] = []
    if mode == "wm_sd":
        for c1, c2 in wm_pairs or []:
            e1, e2 = norm_to_edf.get(normalize_label(c1).upper()), norm_to_edf.get(normalize_label(c2).upper())
            if e1 and e2 and e1 != e2:
                wm_edf_pairs.append((e1, e2))
        wm_edf_pairs = list(dict.fromkeys(wm_edf_pairs))
        if not wm_edf_pairs:
            log.warning("%s: no MNI WM pairs found in EDF; skipping under wm_sd mode", patient)
            return []

    needed_chs = set(pinfo.get("scalp", []))
    for plist in pinfo["pairs"].values():
        for c1, c2 in plist:
            needed_chs.update([c1, c2])
    for e1, e2 in wm_edf_pairs:
        needed_chs.update([e1, e2])

    extracted, found_names, sfreq = load_edf_fast_arrays(edf_path, sorted(needed_chs))
    ch_map = {name: i for i, name in enumerate(found_names)}
    hypno_s, is_stim = _stage_and_mask_stim(patient, pinfo, edf_path, extracted, ch_map, sfreq, cache_dir)

    wm_sd_uv = np.nan
    if mode == "wm_sd":
        wm_idx = [(ch_map[e1], ch_map[e2]) for e1, e2 in wm_edf_pairs if e1 in ch_map and e2 in ch_map]
        wm_sd_uv = _compute_wm_sd_overnight(extracted, wm_idx, sfreq, hypno_s, is_stim, pp)
        if not (np.isfinite(wm_sd_uv) and wm_sd_uv > 0):
            log.warning("%s: no clean WM pairs after QC; skipping under wm_sd mode", patient)
            return []

    pair_meta = [
        (cat, f"{c1}-{c2}", ch_map[c1], ch_map[c2])
        for cat, plist in pinfo["pairs"].items()
        for c1, c2 in plist
        if c1 in ch_map and c2 in ch_map
    ]
    if not pair_meta:
        return []

    n_pairs, n_samples = len(pair_meta), extracted.shape[1]
    bip_mat = np.empty((n_pairs, n_samples), dtype=np.float32)
    for k, (_, _, i1, i2) in enumerate(pair_meta):
        np.subtract(extracted[i1], extracted[i2], out=bip_mat[k])
        bip_mat[k] *= np.float32(1e6)
    del extracted
    gc.collect()

    ep_len = float(pp.get("epoch_len", 4.0))
    samples_per_4s = int(round(ep_len * sfreq))
    ep_records = []
    for ep_idx, st in enumerate(hypno_s):
        if is_stim[ep_idx] or st not in ALL_STAGES:
            continue
        t0_s = ep_idx * 30.0
        for sub in range(7):
            s0 = int(round((t0_s + sub * ep_len) * sfreq))
            if s0 + samples_per_4s <= n_samples:
                ep_records.append((st, s0))
    if not ep_records:
        return []

    n_ep_all = len(ep_records)
    ep_stages = np.array([r[0] for r in ep_records])
    starts_arr = np.asarray([r[1] for r in ep_records], dtype=np.int64)
    off_arr = np.arange(samples_per_4s, dtype=np.int64)[None, :]
    ep_hp100 = np.full((n_ep_all, n_pairs), np.nan, dtype=np.float32)
    harmonics = np.arange(pp["line_freq"], sfreq / 2.0 - 1.0, pp["line_freq"])

    for k in range(n_pairs):
        row64 = bip_mat[k].astype(np.float64)
        row64 = mne.filter.notch_filter(row64, sfreq, harmonics, verbose="error", n_jobs=1)
        ep_hp100[:, k] = _compute_hp100_epoch_rms(row64, sfreq, starts_arr, off_arr, pp)
        row64 = mne.filter.filter_data(row64, sfreq, l_freq=pp["highpass"], h_freq=None, verbose="error", n_jobs=1)
        bip_mat[k] = row64.astype(np.float32)
        del row64
    gc.collect()

    ep_tensor = np.empty((n_ep_all, n_pairs, samples_per_4s), dtype=np.float32)
    for e_i, (_, s0) in enumerate(ep_records):
        ep_tensor[e_i] = bip_mat[:, s0 : s0 + samples_per_4s]
    del bip_mat
    gc.collect()

    sd_ep = ep_tensor.std(axis=-1)
    ptp_ep = np.ptp(ep_tensor, axis=-1)
    valid = (sd_ep >= 0.1) & (ptp_ep <= 1500.0)
    base_mask = np.isin(ep_stages, BASE_STAGES)
    for k in range(n_pairs):
        v = valid[:, k] & base_mask
        if v.sum() < 10:
            v = valid[:, k]
        if v.sum() >= 10:
            med = np.median(ptp_ep[v, k])
            mad = 1.4826 * np.median(np.abs(ptp_ep[v, k] - med))
            valid[:, k] &= ptp_ep[:, k] <= (med + (pp["ptp_mad_k"] + 2.0) * max(mad, 1e-12))
    valid[(1.0 - valid.mean(axis=1)) > pp["max_bad_channel_frac"], :] = False

    for st in ALL_STAGES:
        st_mask = ep_stages == st
        if not st_mask.any():
            continue
        for k in range(n_pairs):
            idx_v = np.where(st_mask & valid[:, k])[0]
            if len(idx_v) >= 10:
                med = np.median(ptp_ep[idx_v, k])
                mad = 1.4826 * np.median(np.abs(ptp_ep[idx_v, k] - med))
                valid[idx_v[ptp_ep[idx_v, k] > (med + pp["ptp_mad_k"] * max(mad, 1e-12))], k] = False

    # Region-balanced patient pooled SD across BASE_STAGES (always recorded for auditability)
    cat_vars = []
    for cat in REGION_ORDER:
        pair_vars = []
        for k, (c_cat, _, _, _) in enumerate(pair_meta):
            if c_cat != cat:
                continue
            st_vars = [
                float(np.mean(ep_tensor[(ep_stages == st) & valid[:, k], k, :] ** 2))
                for st in BASE_STAGES
                if int(((ep_stages == st) & valid[:, k]).sum()) >= 5
            ]
            if st_vars:
                pair_vars.append(float(np.mean(st_vars)))
        if pair_vars:
            cat_vars.append(float(np.mean(pair_vars)))
    pooled_sd_uv = float(np.sqrt(np.mean(cat_vars))) if cat_vars else np.nan
    denom_uv = wm_sd_uv if mode == "wm_sd" else (pooled_sd_uv if mode in ("pooled_sd", "channel_sd") else 1.0)

    nper_nat = int(round(2.0 * sfreq))
    nper_256 = int(round(2.0 * 256.0))
    line_freq = float(pp["line_freq"])
    rows = []
    for st in ALL_STAGES:
        st_mask = ep_stages == st
        for k, (cat, pair_name, _, _) in enumerate(pair_meta):
            sel = st_mask & valid[:, k]
            if int(sel.sum()) < 15:
                continue
            ep_nat = ep_tensor[sel, k, :].astype(np.float64)
            ep_256 = _resample_epochs(ep_nat, sfreq, 256.0)

            f_nat, p_nat = signal.welch(ep_nat / denom_uv, sfreq, window="hann", nperseg=nper_nat, noverlap=nper_nat // 2, axis=-1)
            nh_nat = _harmonic_mask(f_nat, line_freq, 2.0)
            rms_hf_norm = np.sqrt(_band_variance(f_nat, p_nat, 100.0, 400.0, nh_nat))

            f_256, p_256 = signal.welch(ep_256 / denom_uv, 256.0, window="hann", nperseg=nper_256, noverlap=nper_256 // 2, axis=-1)
            nh_256 = _harmonic_mask(f_256, line_freq, 2.0)
            spec_m, _ = fit_spectrum(f_256, p_256.mean(axis=0), sp)
            if not spec_m.get("fit_ok") or spec_m.get("r2", 0.0) < sp.get("min_r2", 0.8):
                continue

            hp_uv = float(np.nanmean(ep_hp100[sel, k]))
            bb_uv = float(ep_nat.std())
            rows.append(dict(
                patient=patient,
                stage=st,
                cls=cat,
                pair=pair_name,
                n_epochs=int(sel.sum()),
                norm_mode=mode,
                denom_sd_uv=float(denom_uv),
                pooled_sd_uv=float(pooled_sd_uv),
                wm_sd_uv=float(wm_sd_uv),
                broadband_sd_uv=bb_uv,
                broadband_sd_norm=bb_uv / denom_uv,
                rms_hf_uv=float(np.mean(rms_hf_norm * denom_uv)),
                rms_hf_norm=float(np.mean(rms_hf_norm)),
                offset=float(spec_m["offset"]),
                exponent=float(spec_m["exponent"]),
                delta_power=float(np.mean(_band_variance(f_256, p_256, 1.0, 4.0, nh_256))),
                theta_power=float(np.mean(_band_variance(f_256, p_256, 4.0, 8.0, nh_256))),
                alpha_power=float(np.mean(_band_variance(f_256, p_256, 8.0, 13.0, nh_256))),
                spindle_power=float(np.mean(_band_variance(f_256, p_256, 11.0, 16.0, nh_256))),
                beta_power=float(np.mean(_band_variance(f_256, p_256, 13.0, 30.0, nh_256))),
                periodic_auc=float(spec_m["periodic_auc"]),
                max_peak_pw=float(spec_m["max_peak_pw"]),
                n_peaks=int(spec_m["n_peaks"]),
                pp_theta=float(spec_m["pp_theta"]),
                pp_alpha=float(spec_m["pp_alpha"]),
                pp_beta=float(spec_m["pp_beta"]),
                r_squared=float(spec_m["r2"]),
                rms_hp100_uv=hp_uv,
                rms_hp100=float(hp_uv / denom_uv) if np.isfinite(hp_uv) and denom_uv > 0 else np.nan,
            ))

    del ep_tensor
    gc.collect()
    if cache_dir is not None and rows:
        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(cache_dir / f"{patient}.csv", index=False)
    log.info("sleep %s: %d pair-stage rows (denom=%.2f uV) in %.1fs", patient, len(rows), denom_uv, time.time() - t0)
    return rows


def run_sleep_cohort(cfg: Config, force: bool = False, only: str | None = None) -> pd.DataFrame:
    """Run Aim 3 overnight sleep extraction across all subjects defined in `paths.sleep_cohort`."""
    from joblib import Parallel, delayed

    cohort_path = cfg.opt_path("sleep_cohort")
    if cohort_path is None or not cohort_path.exists():
        log.warning("sleep_cohort YAML not configured or missing (%s); skipping Aim 3 extraction", cohort_path)
        return pd.DataFrame()

    cohort = yaml.safe_load(cohort_path.read_text(encoding="utf-8")) or {}
    patients = cohort.get("patients", cohort)
    if only:
        patients = {k: v for k, v in patients.items() if only in k}

    out_dir = cfg.deriv("sleep", "x").parent
    cache_dir = out_dir / "patient_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    loc_path = cfg.deriv("localization", "pairs.csv", mkdir=False)
    loc_pairs = pd.read_csv(loc_path) if loc_path.exists() else None
    mode = get_norm_mode(cfg)

    def _run_one(pat: str, pinfo: dict) -> list[dict]:
        cfile = cache_dir / f"{pat}.csv"
        if cfile.exists() and not force:
            return pd.read_csv(cfile).to_dict("records")
        wm = _resolve_wm_pairs(pat, pinfo, cfg, loc_pairs) if mode == "wm_sd" else None
        return process_patient_sleep(pat, pinfo, cfg, wm_pairs=wm, cache_dir=cache_dir)

    chunks = Parallel(n_jobs=cfg.get("n_jobs", 1))(
        delayed(_run_one)(pat, pinfo) for pat, pinfo in patients.items()
    )
    all_rows = [r for ch in chunks for r in ch]
    df = pd.DataFrame(all_rows)
    if df.empty:
        log.warning("Aim 3 sleep cohort produced 0 rows")
        return df

    df.to_csv(out_dir / "sleep_specificity_metrics.csv", index=False)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "n_epochs"]
    pm = df.groupby(["patient", "stage", "cls"])[num_cols].mean().reset_index()
    pm.to_csv(out_dir / "sleep_specificity_summary.csv", index=False)
    log.info("Aim 3 sleep saved: %d rows across %d patients -> %s", len(df), df["patient"].nunique(), out_dir)
    return df

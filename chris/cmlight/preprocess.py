"""Signal preprocessing: filtering, resampling, artifact QC, WM-SD/channel-SD normalization, PSD, and 100 Hz HP RMS."""
from __future__ import annotations

import logging
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy import signal

from .channels import apply_bipolar
from .io import open_raw

log = logging.getLogger(__name__)


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x)
    mad = 1.4826 * np.nanmedian(np.abs(x - med))
    return (x - med) / mad if mad > 0 else np.zeros_like(x)


def load_segment(edf_path, edf_names: list[str], tmin: float, tmax: float | None):
    """Read requested channels in [tmin, tmax] from an EDF -> (data_volts[ch, n], sfreq, loaded_names)."""
    raw = open_raw(edf_path, include=list(edf_names), preload=False)
    sfreq = float(raw.info["sfreq"])
    s0 = max(0, int(round(tmin * sfreq)))
    s1 = min(raw.n_times, int(round(tmax * sfreq))) if tmax is not None else raw.n_times
    data = raw.get_data(start=s0, stop=s1)
    return data, sfreq, list(raw.ch_names)


def quality_scan(edf_path, edf_names: list[str], qs: dict, line_freq: float = 60.0) -> list[tuple[float, float]]:
    """Scan target contacts in coarse blocks to flag dead, disconnected, or line-dominated intervals."""
    if not edf_names:
        return []
    raw = open_raw(edf_path, include=list(edf_names), preload=False)
    if not raw.ch_names:
        return []
    sfreq = float(raw.info["sfreq"])
    bs = int(round(qs["block_s"] * sfreq))
    nper = int(round(2 * sfreq))
    bad = []
    for s0 in range(0, raw.n_times, bs):
        s1 = min(s0 + bs, raw.n_times)
        if s1 - s0 < nper:
            break
        x = raw.get_data(start=s0, stop=s1)
        sd = x.std(axis=1)
        f, p = signal.welch(x, fs=sfreq, nperseg=nper, axis=1)
        tot = p[:, (f >= 1) & (f <= min(100, sfreq / 2 - 1))].sum(axis=1)
        line = p[:, np.abs(f - line_freq) <= 2].sum(axis=1)
        lr = line / np.maximum(tot, 1e-30)
        ok = (sd >= qs["min_std"]) & (sd <= qs["max_std"]) & (lr <= qs["max_line_ratio"])
        if not ok.any():
            bad.append((s0 / sfreq, s1 / sfreq))
    return bad


def detect_bad_channels(data: np.ndarray, sfreq: float, pp: dict) -> pd.DataFrame:
    """Flag flat, extreme-variance, or line-noise-dominated monopolar contacts."""
    sd = data.std(axis=1)
    flat = sd < pp["flat_std"]
    lv = np.where(flat, np.nan, np.log10(np.maximum(sd**2, 1e-30)))
    z = _robust_z(lv)
    f, p = signal.welch(data, fs=sfreq, nperseg=min(data.shape[1], int(2 * sfreq)), axis=1)
    tot = p[:, (f >= 1) & (f <= min(100, sfreq / 2 - 1))].sum(axis=1)
    line = p[:, np.abs(f - pp["line_freq"]) <= 2].sum(axis=1)
    lr = np.where(tot > 0, line / tot, 0.0)
    reasons = []
    for fl, zi, li in zip(flat, z, lr):
        r = []
        if fl:
            r.append("flat")
        if np.isfinite(zi) and abs(zi) > pp["bad_logvar_z"]:
            r.append(f"logvar_z={zi:.1f}")
        if li > pp["bad_line_ratio"]:
            r.append(f"line={li:.2f}")
        reasons.append(";".join(r))
    return pd.DataFrame(dict(std=sd, logvar_z=z, line_ratio=lr, bad=[bool(r) for r in reasons], reason=reasons))


def filter_resample(data: np.ndarray, sfreq: float, pp: dict, chunk: int = 32) -> tuple[np.ndarray, float]:
    """Polyphase resample -> 60 Hz harmonic notch -> high-pass (chunked for low peak RAM)."""
    target = float(pp["resample_sfreq"])
    frac = Fraction(target / sfreq).limit_denominator(1000) if abs(sfreq - target) > 0.5 else None
    fs = sfreq * frac.numerator / frac.denominator if frac else sfreq
    out = []
    for i in range(0, len(data), chunk):
        x = data[i : i + chunk].astype(np.float64, copy=True)
        if frac:
            x = signal.resample_poly(x, frac.numerator, frac.denominator, axis=1)
        f0 = float(pp["line_freq"])
        for h in range(1, int(fs / 2 / f0)):
            b, a = signal.iirnotch(h * f0, Q=30.0, fs=fs)
            x = signal.filtfilt(b, a, x, axis=1)
        sos = signal.butter(4, float(pp["highpass"]), btype="highpass", fs=fs, output="sos")
        x = signal.sosfiltfilt(sos, x, axis=1)
        out.append(x)
    return np.concatenate(out, axis=0), fs


def epoch_and_reject(
    x: np.ndarray,
    fs: float,
    t0: float,
    excl: list[tuple[float, float]],
    pp: dict,
):
    """Cut bipolar signal into non-overlapping epochs and reject artifacts -> (ep, valid, qc)."""
    L = int(round(pp["epoch_len"] * fs))
    n_ep = x.shape[1] // L
    if n_ep == 0:
        return np.empty((0, x.shape[0], L)), np.empty((0, x.shape[0]), bool), dict(n_epochs_total=0)
    ep = x[:, : n_ep * L].reshape(x.shape[0], n_ep, L).transpose(1, 0, 2)
    t_ep = t0 + np.arange(n_ep) * pp["epoch_len"]

    bad_time = np.zeros(n_ep, bool)
    for a, b in excl:
        bad_time |= (t_ep + pp["epoch_len"] > a) & (t_ep < b)

    sd = ep.std(axis=2)
    ptp = np.ptp(ep, axis=2)
    flat = sd < pp["flat_std"]
    ok_for_stats = ~bad_time[:, None] & ~flat
    med = np.array([np.median(ptp[ok_for_stats[:, c], c]) if ok_for_stats[:, c].any() else np.nan for c in range(x.shape[0])])
    mad = np.array([
        1.4826 * np.median(np.abs(ptp[ok_for_stats[:, c], c] - med[c])) if ok_for_stats[:, c].any() else np.nan
        for c in range(x.shape[0])
    ])
    hi = ptp > (med + pp["ptp_mad_k"] * mad)[None, :]
    valid = ~bad_time[:, None] & ~flat & ~hi
    bad_global = (~valid).mean(axis=1) > pp["max_bad_channel_frac"]
    valid[bad_global] = False
    qc = dict(
        n_epochs_total=int(n_ep),
        n_epochs_excluded=int(bad_time.sum()),
        n_epochs_global_bad=int((bad_global & ~bad_time).sum()),
        median_valid_epochs=float(np.median(valid.sum(axis=0))),
    )
    return ep, valid, qc


def epoch_psd(ep: np.ndarray, valid: np.ndarray, fs: float, sp: dict):
    """Welch PSD averaged over each pair's clean epochs -> (freqs, psd[n_pairs, n_freq], n_epochs)."""
    nper = int(round(sp["welch_win"] * fs))
    n_ch = ep.shape[1]
    n_f = nper // 2 + 1
    freqs = np.fft.rfftfreq(nper, 1 / fs)
    psd = np.full((n_ch, n_f), np.nan)
    n_ep = valid.sum(axis=0).astype(int)
    avg = sp.get("psd_average", "mean")
    for c in range(n_ch):
        if n_ep[c] == 0:
            continue
        freqs, p = signal.welch(ep[valid[:, c], c], fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, axis=-1)
        psd[c] = np.median(p, axis=0) if avg == "median" else p.mean(axis=0)
    return freqs, psd, n_ep


def compute_hp100_rms_from_native(
    data: np.ndarray,
    contacts: list[str],
    pairs: pd.DataFrame,
    sfreq: float,
    valid: np.ndarray,
    denom_uv: np.ndarray,
    pp: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute native-rate 100-450 Hz time-series RMS over identical clean 4 s epochs.

    Returns (rms_norm, rms_uv), both float64 of length len(pairs).
    Recordings below `hp100_min_sfreq` (default 1024 Hz) return NaN.
    """
    n_pairs = len(pairs)
    nan_arr = np.full(n_pairs, np.nan, dtype=np.float64)
    min_sfreq = float(pp.get("hp100_min_sfreq", 1024.0))
    if n_pairs == 0 or valid.shape[0] == 0 or sfreq < min_sfreq:
        return nan_arr, nan_arr.copy()

    l_freq = float(pp.get("hp100_l_freq", 100.0))
    h_freq = min(float(pp.get("hp100_h_freq", 450.0)), float(sfreq / 2.0 - 1.0))
    line_freq = float(pp.get("line_freq", 60.0))
    epoch_len = float(pp["epoch_len"])
    L_nat = int(round(epoch_len * sfreq))
    n_ep = min(valid.shape[0], data.shape[1] // L_nat)
    if n_ep == 0:
        return nan_arr, nan_arr.copy()

    import mne

    idx_map = {c: i for i, c in enumerate(contacts)}
    harmonics = np.arange(line_freq, sfreq / 2.0 - 1.0, line_freq)
    rms_uv = np.full(n_pairs, np.nan, dtype=np.float64)

    for c, (ca, cb) in enumerate(zip(pairs["contact_a"], pairs["contact_b"])):
        v_mask = valid[:n_ep, c]
        if not v_mask.any():
            continue
        ia, ib = idx_map.get(ca), idx_map.get(cb)
        if ia is None or ib is None:
            continue
        sig = (data[ia, : n_ep * L_nat].astype(np.float64) - data[ib, : n_ep * L_nat].astype(np.float64)) * 1e6
        if len(harmonics):
            sig = mne.filter.notch_filter(sig, sfreq, harmonics, verbose="error", n_jobs=1)
        hp = mne.filter.filter_data(sig, sfreq, l_freq=l_freq, h_freq=h_freq, verbose="error", n_jobs=1)
        ep_hp = hp.reshape(n_ep, L_nat)[v_mask]
        rms_uv[c] = float(np.mean(np.sqrt(np.mean(ep_hp**2, axis=-1))))

    norm_mode = pp.get("normalize_mode") or ("channel_sd" if pp.get("normalize_channel_sd") else "none")
    if norm_mode in ("channel_sd", "wm_sd", "pooled_sd"):
        with np.errstate(invalid="ignore", divide="ignore"):
            rms_norm = np.where((denom_uv > 0) & np.isfinite(denom_uv), rms_uv / denom_uv, np.nan)
    else:
        rms_norm = rms_uv.copy()
    return rms_norm, rms_uv


def resolve_norm_denom_uv(
    sd_uv: np.ndarray,
    pairs: pd.DataFrame,
    pair_bad: pd.Series,
    pp: dict,
) -> tuple[np.ndarray, float]:
    """Return per-pair normalization denominator in uV and recording-level wm_sd_uv (or NaN)."""
    norm_mode = pp.get("normalize_mode") or ("channel_sd" if pp.get("normalize_channel_sd") else "none")
    max_wm_uv = float(pp.get("wm_max_sd_uv", 500.0))
    if norm_mode == "wm_sd":
        if "region" in pairs.columns:
            wm_mask = (
                (pairs["region"].astype(str).values == "WM")
                & (~pair_bad.values)
                & np.isfinite(sd_uv)
                & (sd_uv > 0)
                & (sd_uv < max_wm_uv)
            )
        else:
            wm_mask = np.zeros(len(sd_uv), dtype=bool)
        wm_sd_uv = float(np.median(sd_uv[wm_mask])) if wm_mask.any() else np.nan
        return np.full(len(sd_uv), wm_sd_uv, dtype=np.float64), wm_sd_uv
    if norm_mode == "channel_sd":
        return sd_uv.copy(), np.nan
    return np.ones(len(sd_uv), dtype=np.float64), np.nan


def process_segment(
    edf_path,
    channels: pd.DataFrame,
    pairs: pd.DataFrame,
    tmin: float,
    tmax: float | None,
    excl: list[tuple[float, float]],
    pp: dict,
    sp: dict,
) -> dict:
    """Single-pass per-segment processing (PSD + 100 Hz HP RMS + WM-SD/channel-SD normalization)."""
    data, sfreq, loaded = load_segment(edf_path, channels["edf_name"].tolist(), tmin, tmax)
    name_map = dict(zip(channels["edf_name"], channels["contact"]))
    contacts = [name_map.get(n, n) for n in loaded]
    x, fs = filter_resample(data, sfreq, pp)
    bad = detect_bad_channels(x, fs, pp)
    bad.insert(0, "contact", contacts)
    invalid = set(channels.loc[~channels["valid"].astype(bool), "contact"])
    bad.loc[bad["contact"].isin(invalid), ["bad", "reason"]] = [True, "DataValid=FALSE"]
    bad_set = set(bad.loc[bad["bad"], "contact"])
    pairs = pairs[pairs["contact_a"].isin(contacts) & pairs["contact_b"].isin(contacts)].reset_index(drop=True)
    xb = apply_bipolar(x, contacts, pairs)
    del x
    ep, valid, qc = epoch_and_reject(xb, fs, max(0.0, float(tmin)), excl, pp)
    del xb
    pair_bad = pairs["contact_a"].isin(bad_set) | pairs["contact_b"].isin(bad_set)
    valid[:, pair_bad.values] = False

    sd_uv = np.full(len(pairs), np.nan, dtype=np.float64)
    ep = np.ascontiguousarray(ep)
    for c in range(ep.shape[1]):
        v = valid[:, c]
        if v.any():
            sd_c = float(ep[v, c, :].std())
            if np.isfinite(sd_c) and sd_c > 0:
                sd_uv[c] = sd_c * 1e6

    norm_mode = pp.get("normalize_mode") or ("channel_sd" if pp.get("normalize_channel_sd") else "none")
    denom_uv, wm_sd_uv = resolve_norm_denom_uv(sd_uv, pairs, pair_bad, pp)
    if norm_mode in ("channel_sd", "wm_sd"):
        for c in range(ep.shape[1]):
            if np.isfinite(denom_uv[c]) and denom_uv[c] > 0:
                ep[:, c, :] /= denom_uv[c] * 1e-6
            else:
                valid[:, c] = False

    rms_hp100, rms_hp100_uv = compute_hp100_rms_from_native(data, contacts, pairs, sfreq, valid, denom_uv, pp)
    del data

    f, psd, n_ep = epoch_psd(ep, valid, fs, sp)
    qc.update(sfreq_native=sfreq, sfreq=fs, n_pairs=len(pairs), n_bad_contacts=len(bad_set), wm_sd_uv=wm_sd_uv)
    return dict(
        freqs=f,
        psd=psd,
        n_epochs=n_ep,
        pairs=pairs.assign(pair_bad_contact=pair_bad.values),
        bad_channels=bad,
        qc=qc,
        rms_hp100=rms_hp100,
        rms_hp100_uv=rms_hp100_uv,
        sd_uv=sd_uv,
        wm_sd_uv=wm_sd_uv,
    )

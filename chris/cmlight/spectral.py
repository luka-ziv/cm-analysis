"""Spectral parameterization (aperiodic 1/f + periodic Gaussian peaks) via FOOOF/specparam."""
from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore", message=".*fooof.*deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="fooof")


def _fit_model(freqs: np.ndarray, spectrum: np.ndarray, fit_range, fooof_cfg: dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from fooof import FOOOF as ModelCls
            from fooof.sim.gen import gen_aperiodic, gen_periodic
        except ImportError:
            from specparam import SpectralModel as ModelCls
            from specparam.sim.gen import gen_aperiodic, gen_periodic

    fm = ModelCls(
        peak_width_limits=tuple(fooof_cfg["peak_width_limits"]),
        max_n_peaks=fooof_cfg["max_n_peaks"],
        min_peak_height=fooof_cfg["min_peak_height"],
        peak_threshold=fooof_cfg["peak_threshold"],
        aperiodic_mode=fooof_cfg["aperiodic_mode"],
        verbose=False,
    )
    fm.fit(freqs, spectrum, list(fit_range))
    if not fm.has_model:
        return None
    ap = gen_aperiodic(fm.freqs, fm.aperiodic_params_)
    per = (
        gen_periodic(fm.freqs, np.ndarray.flatten(fm.gaussian_params_))
        if len(fm.gaussian_params_)
        else np.zeros_like(fm.freqs)
    )
    return dict(
        freqs=fm.freqs,
        log_power=fm.power_spectrum,
        aperiodic=ap,
        periodic=per,
        aperiodic_params=fm.aperiodic_params_,
        peak_params=fm.peak_params_,
        r2=fm.r_squared_,
        error=fm.error_,
        mode=fooof_cfg["aperiodic_mode"],
    )


def fit_spectrum(freqs: np.ndarray, spectrum: np.ndarray, sp: dict) -> tuple[dict, dict | None]:
    """Fit one PSD; returns (metrics dict, model dict or None)."""
    bands = sp["bands"]
    m: dict = {"fit_ok": False}
    if not np.all(np.isfinite(spectrum)) or np.any(spectrum <= 0):
        return m, None
    model = _fit_model(freqs, spectrum, sp["fit_range"], sp["fooof"])
    if model is None:
        return m, None
    f, ap, per, lp = model["freqs"], model["aperiodic"], model["periodic"], model["log_power"]
    df = float(np.median(np.diff(f)))
    app = model["aperiodic_params"]
    m.update(fit_ok=True, offset=float(app[0]), exponent=float(app[-1]), r2=float(model["r2"]), error=float(model["error"]))
    if model["mode"] == "knee":
        m["knee"] = float(app[1])
    pk = np.atleast_2d(model["peak_params"]) if len(model["peak_params"]) else np.empty((0, 3))
    m["n_peaks"] = int(len(pk))
    m["max_peak_pw"] = float(pk[:, 1].max()) if len(pk) else 0.0
    m["periodic_auc"] = float(np.clip(per, 0, None).sum() * df)
    flat = lp - ap
    for b, (lo, hi) in bands.items():
        sel = (f >= lo) & (f < hi)
        m[f"pp_{b}"] = float(flat[sel].mean()) if sel.any() else np.nan
        inb = pk[(pk[:, 0] >= lo) & (pk[:, 0] < hi)] if len(pk) else pk
        m[f"has_peak_{b}"] = int(len(inb) > 0)
        if len(inb):
            j = int(np.argmax(inb[:, 1]))
            m[f"peak_pw_{b}"], m[f"peak_cf_{b}"] = float(inb[j, 1]), float(inb[j, 0])
        else:
            m[f"peak_pw_{b}"], m[f"peak_cf_{b}"] = 0.0, np.nan
    m["has_peak_any"] = int(len(pk) > 0)
    return m, model

"""Synthetic unit tests for cm_light (run: pytest -q)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from cmlight import annotations as annot
from cmlight.channels import bipolar_pairs, parse_contact, select_depth_channels
from cmlight.config import get_norm_mode, load_config
from cmlight.localize import apply_curated, curated_shaft_map, load_curated
from cmlight.preprocess import compute_hp100_rms_from_native, epoch_and_reject, epoch_psd, resolve_norm_denom_uv
from cmlight.spectral import fit_spectrum
from cmlight.stats import aim3_sleep_stats

CFG = load_config()
FS = 256.0


def _pink(n: int, exponent: float, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / FS)
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    spec[1:] /= f[1:] ** (exponent / 2)
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return x / x.std()


def _signals(osc_amp: float, seconds: int = 300, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    bg = _pink(n, 2.0, rng)
    env = np.clip(np.convolve(rng.standard_normal(n), np.ones(256) / 16, "same"), 0, None)
    osc = osc_amp * env * (np.sin(2 * np.pi * 10 * t) + 0.6 * np.sin(2 * np.pi * 20 * t))
    return (bg + osc) * 1e-5


def _metrics(x: np.ndarray) -> dict:
    pp, sp = CFG["preprocessing"], CFG["spectral"]
    ep, valid, _ = epoch_and_reject(x[None, :], FS, 0.0, [], pp)
    f, psd, _ = epoch_psd(ep, valid, FS, sp)
    m, _ = fit_spectrum(f, psd[0], sp)
    return m


def test_oscillatory_vs_aperiodic():
    m_osc, m_flat = _metrics(_signals(0.02)), _metrics(_signals(0.0))
    assert m_osc["fit_ok"] and m_flat["fit_ok"]
    assert m_osc["periodic_auc"] > m_flat["periodic_auc"] + 0.1
    assert m_osc["has_peak_alpha"] == 1
    assert m_osc["pp_alpha"] > m_flat["pp_alpha"]
    assert abs(m_osc["exponent"] - m_flat["exponent"]) < 0.1


def test_scale_invariance():
    x = _signals(0.02)
    a, b = _metrics(x), _metrics(10 * x)
    assert abs(a["periodic_auc"] - b["periodic_auc"]) < 1e-6
    assert abs(a["offset"] - b["offset"] - (-2.0)) < 1e-6


def test_contacts_and_pairs():
    assert parse_contact("CMT12") == ("CMT", 12)
    assert parse_contact("S1PI3") == ("S1PI", 3)
    assert parse_contact("A-01") == ("A", 1)
    ch = select_depth_channels(["CM1", "CM2", "CM3", "CM5", "VS1", "VS2", "Cz", "ECG", "X9", "Fp1"], None)
    assert set(ch["contact"]) == {"CM1", "CM2", "CM3", "CM5", "VS1", "VS2"}
    pairs = bipolar_pairs(ch)
    assert set(pairs["pair"]) == {"CM1-CM2", "CM2-CM3", "VS1-VS2"}


def test_labels_type_is_authoritative():
    lab = pd.DataFrame(dict(pinbox=["C3", "C4", "C3x"], label=["C3", "C4", "C3"], type=["SEEG", "EEG", "SEEG"],
                            valid=[True, True, False], x=0, y=0, z=0, tissue=None, region=None))
    ch = select_depth_channels(["C3", "C4"], lab)
    assert list(ch["contact"]) == ["C3"]


def test_gap_and_window_logic():
    ann = pd.DataFrame(dict(
        onset=[0, 10, 100, 120, 125, 400],
        duration=0.0,
        description=["Start Recording", "Stop Recording", "Start Recording", "8 red", "64 gray", "eyes open"],
    ))
    excl = annot.exclusion_intervals(ann, 1000, CFG["anesthesia"]["exclude_annotations"])
    assert any(a <= 10 and b >= 100 for a, b in excl)
    assert any(a <= 105 and b >= 170 for a, b in excl)
    w = annot.propose_state_windows(ann, 1000, "pacu", excl, 5, ["eyes open"])
    assert w[0]["state"] == "PACU" and w[0]["tmin"] >= 400


def test_curated_pairs_override_rule():
    d = Path(tempfile.mkdtemp())
    (d / "cm.csv").write_text("seeg_id,thalamic_contact,targeted_nucleus\nSEEG-SUB01,CM2-CM3,CM\nSEEG-SUB02,T2CM1-T2CM2,CM\n")
    (d / "vs.csv").write_text("seeg_id,vs_contact\nSEEG-SUB02,SMAVS1-SMAVS2\n")
    cur = load_curated(d / "cm.csv", d / "vs.csv")
    assert curated_shaft_map(cur, "SUB02") == {"CM": "T2CM", "VS": "SMAVS"}
    c = pd.DataFrame(dict(shaft="CM", number=[1, 2, 3, 4], region=["CM", "CM", "Thalamus_other", "WM"],
                          atlas_label=["Thal_PuA_R", "Thal_IL_R", "Thal_PuA_R", None], loc_source="atlas"))
    out = apply_curated(c, cur, "SUB01", canonical=False)
    assert list(out["region"]) == ["Thalamus_other", "CM", "CM", "WM"]


def test_wm_sd_normalization_and_broken_lead_guard():
    assert get_norm_mode(CFG) == "wm_sd"
    pairs = pd.DataFrame(dict(pair=["CM1-CM2", "WM1-WM2", "WM2-WM3", "WM3-WM4"], region=["CM", "WM", "WM", "WM"]))
    sd_uv = np.array([20.0, 10.0, 14.0, 3500.0])  # WM3-WM4 is a broken/open lead (>500 uV)
    pair_bad = pd.Series([False, False, False, False])
    denom, wm_sd = resolve_norm_denom_uv(sd_uv, pairs, pair_bad, {"normalize_mode": "wm_sd", "wm_max_sd_uv": 500.0})
    assert abs(wm_sd - 12.0) < 1e-9
    assert np.allclose(denom, 12.0)

    denom_ch, wm_ch = resolve_norm_denom_uv(sd_uv, pairs, pair_bad, {"normalize_mode": "channel_sd"})
    assert np.isnan(wm_ch) and np.allclose(denom_ch, sd_uv)


def test_hp100_rms_native_rate():
    sfreq = 1024.0
    n_ep = 5
    L = int(4 * sfreq)
    t = np.arange(n_ep * L) / sfreq
    # 200 Hz sinusoid with RMS = 10 uV (peak = 10 * sqrt(2) uV = 14.142 uV)
    sig_v = (10.0 * np.sqrt(2.0) * 1e-6) * np.sin(2 * np.pi * 200.0 * t)
    data = np.vstack([sig_v, np.zeros_like(sig_v)])
    pairs = pd.DataFrame(dict(pair=["CM1-CM2"], contact_a=["CM1"], contact_b=["CM2"]))
    valid = np.ones((n_ep, 1), dtype=bool)
    rms_norm, rms_uv = compute_hp100_rms_from_native(
        data, ["CM1", "CM2"], pairs, sfreq, valid, np.array([20.0]),
        {"normalize_mode": "wm_sd", "epoch_len": 4.0, "line_freq": 60.0, "hp100_l_freq": 100.0, "hp100_h_freq": 450.0, "hp100_min_sfreq": 1024.0},
    )
    assert abs(rms_uv[0] - 10.0) < 0.3
    assert abs(rms_norm[0] - 0.5) < 0.02


def test_aim3_sleep_stats():
    rng = np.random.default_rng(42)
    rows = []
    for p in range(6):
        for reg in ("CM", "Frontal", "Temporal"):
            base = 4.0 if reg == "CM" else 8.0
            rows.append(dict(patient=f"SUB-{p:02d}", stage="WAKE", cls=reg,
                             periodic_auc=base + rng.normal(0, 0.3), rms_hp100=(0.20 if reg == "CM" else 0.12) + rng.normal(0, 0.01)))
    st = aim3_sleep_stats(pd.DataFrame(rows), metrics=["periodic_auc", "rms_hp100"])
    ctx_auc = st[(st["metric"] == "periodic_auc") & (st["contrast"] == "CM vs Cortex")].iloc[0]
    ctx_hp = st[(st["metric"] == "rms_hp100") & (st["contrast"] == "CM vs Cortex")].iloc[0]
    assert ctx_auc["cohen_dz"] < -2.0 and ctx_auc["p_wilcoxon"] < 0.05
    assert ctx_hp["cohen_dz"] > 2.0 and ctx_hp["p_wilcoxon"] < 0.05


if __name__ == "__main__":  # works with or without pytest: python tests/test_synthetic.py
    import sys
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


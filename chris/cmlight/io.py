"""Unified EDF/EDF+ I/O: fast header reader, selective binary channel extractor, and label utilities."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- EDF header & fast extractor
def _unit_scale(dim: str) -> float:
    d = dim.strip().lower()
    if d in ("uv", "µv", "\xb5v") or "uv" in d:
        return 1e-6
    if d == "mv":
        return 1e-3
    if d == "v":
        return 1.0
    return 1e-6


def read_edf_header(path: str | Path) -> dict:
    """Fast header-only EDF/EDF+ parser (no data/annotation scan). Handles n_records == -1."""
    path = Path(path)
    with open(path, "rb") as f:
        h = f.read(256)
        if len(h) < 256:
            raise ValueError(f"Truncated EDF header: {path}")
        version = h[:8].decode("ascii", errors="ignore").strip()
        start_date = h[168:176].decode("ascii", errors="ignore").strip()
        start_time = h[176:184].decode("ascii", errors="ignore").strip()
        header_bytes = int(h[184:192].decode("ascii", errors="ignore").strip())
        n_rec = int(h[236:244].decode("ascii", errors="ignore").strip())
        rec_dur = float(h[244:252].decode("ascii", errors="ignore").strip())
        ns = int(h[252:256].decode("ascii", errors="ignore").strip())
        rest = f.read(ns * 256)

    def _field(offset_mult: int, width: int) -> list[str]:
        base = offset_mult * ns
        return [
            rest[base + i * width : base + (i + 1) * width].decode("ascii", errors="replace").strip()
            for i in range(ns)
        ]

    labels = _field(0, 16)
    phys_dim = _field(96, 8)
    phys_min = [float(x) if x else 0.0 for x in _field(104, 8)]
    phys_max = [float(x) if x else 1.0 for x in _field(112, 8)]
    dig_min = [int(x) if x.lstrip("-+").isdigit() else -32768 for x in _field(120, 8)]
    dig_max = [int(x) if x.lstrip("-+").isdigit() else 32767 for x in _field(128, 8)]
    spr = np.array([int(x) if x.isdigit() else 0 for x in _field(216, 8)], dtype=np.int64)

    rec_samples = int(spr.sum())
    bytes_per_rec = rec_samples * 2
    if n_rec < 0 and bytes_per_rec > 0:
        n_rec = (path.stat().st_size - header_bytes) // bytes_per_rec

    sfreq = spr / rec_dur if rec_dur > 0 else spr.astype(float)
    return dict(
        version=version,
        header_bytes=header_bytes,
        n_records=int(n_rec),
        record_duration=float(rec_dur),
        duration=float(n_rec * rec_dur),
        n_channels=ns,
        labels=labels,
        sfreq=sfreq,
        phys_dim=phys_dim,
        phys_min=phys_min,
        phys_max=phys_max,
        dig_min=dig_min,
        dig_max=dig_max,
        spr=spr.tolist(),
        rec_samples=rec_samples,
        bytes_per_rec=bytes_per_rec,
        start_date=start_date,
        start_time=start_time,
    )


def load_edf_fast_arrays(
    edf_path: str | Path,
    needed_channels: list[str],
    chunk_records: int = 2000,
) -> tuple[np.ndarray, list[str], float]:
    """Selective binary EDF/EDF+ extractor returning (data_volts[n_ch, n_samp], ch_names, sfreq).

    Bit-exact with MNE's EDF calibration while avoiding slow annotation parsing on multi-hour files.
    """
    edf_path = Path(edf_path)
    hdr = read_edf_header(edf_path)
    labels = hdr["labels"]
    spr = hdr["spr"]
    n_records = hdr["n_records"]
    rec_dur = hdr["record_duration"]
    rec_samples = hdr["rec_samples"]
    bytes_per_rec = hdr["bytes_per_rec"]

    offsets = np.cumsum([0] + spr[:-1])
    norm_to_idx: dict[str, int] = {}
    for i, lbl in enumerate(labels):
        norm_to_idx.setdefault(lbl.strip().upper(), i)
        norm_to_idx.setdefault(normalize_label(lbl).upper(), i)

    found_indices: list[int] = []
    found_names: list[str] = []
    seen: set[int] = set()
    for ch in needed_channels:
        idx = norm_to_idx.get(ch.strip().upper())
        if idx is None:
            idx = norm_to_idx.get(normalize_label(ch).upper())
        if idx is not None and idx not in seen:
            seen.add(idx)
            found_indices.append(idx)
            found_names.append(ch)

    if not found_indices:
        raise ValueError(f"None of requested channels {needed_channels[:6]} found in {edf_path.name}")

    target_spr = spr[found_indices[0]]
    for idx, ch in zip(found_indices, found_names):
        if spr[idx] != target_spr:
            raise ValueError(f"Mismatched samples-per-record for {ch} ({spr[idx]} vs {target_spr})")

    sfreq = float(target_spr / rec_dur)
    total_samples = n_records * target_spr
    n_sel = len(found_indices)

    gains = np.empty(n_sel, dtype=np.float64)
    dc_offsets = np.empty(n_sel, dtype=np.float64)
    for k, idx in enumerate(found_indices):
        unit = _unit_scale(hdr["phys_dim"][idx])
        pmin, pmax = hdr["phys_min"][idx] * unit, hdr["phys_max"][idx] * unit
        dmin, dmax = hdr["dig_min"][idx], hdr["dig_max"][idx]
        g = (pmax - pmin) / (dmax - dmin) if dmax != dmin else 1.0
        gains[k] = g
        dc_offsets[k] = pmin - g * dmin

    out = np.empty((n_sel, total_samples), dtype=np.float32)
    with open(edf_path, "rb") as f:
        f.seek(hdr["header_bytes"])
        rec_done = 0
        while rec_done < n_records:
            batch = min(chunk_records, n_records - rec_done)
            raw_bytes = f.read(batch * bytes_per_rec)
            actual = len(raw_bytes) // bytes_per_rec
            if actual == 0:
                break
            buf = np.frombuffer(raw_bytes[: actual * bytes_per_rec], dtype="<i2").reshape(actual, rec_samples)
            s0 = rec_done * target_spr
            s1 = (rec_done + actual) * target_spr
            for k, idx in enumerate(found_indices):
                off = int(offsets[idx])
                seg = buf[:, off : off + target_spr].reshape(-1).astype(np.float64)
                out[k, s0:s1] = (seg * gains[k] + dc_offsets[k]).astype(np.float32)
            rec_done += actual

    if rec_done < n_records:
        out = out[:, : rec_done * target_spr]
    return out, found_names, sfreq


# ----------------------------------------------------------------------------- labels
def normalize_label(name: str) -> str:
    """Strip whitespace and common EDF prefixes/suffixes (e.g. 'EEG CM1-Ref' -> 'CM1')."""
    s = str(name).strip()
    s = re.sub(r"^(EEG|SEEG|POL)\s+", "", s, flags=re.I)
    s = re.sub(r"[-_ ]?(Ref|REF|ref)$", "", s)
    return s.replace(" ", "")


def read_labels(path: str | Path) -> pd.DataFrame:
    """Read a *.labels.csv into a normalized frame: pinbox, label, type, valid, x, y, z, tissue, region."""
    df = pd.read_csv(path, encoding_errors="replace", dtype=str)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c]]
    ren = {
        "Pinbox": "pinbox", "Natus": "pinbox", "Label": "label", "Type": "type",
        "DataValid": "valid", "LocX": "x", "LocY": "y", "LocZ": "z",
        "mni_x": "x", "mni_y": "y", "mni_z": "z", "LocTissue": "tissue", "Region": "region",
    }
    df = df.rename(columns=ren)
    cols = ["pinbox", "label", "type", "valid", "x", "y", "z", "tissue", "region"]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    df["pinbox"] = df["pinbox"].fillna("").map(lambda s: str(s).strip())
    df["label"] = df["label"].fillna("").map(lambda s: str(s).strip())
    df.loc[df["label"] == "", "label"] = df["pinbox"]
    df = df[df["label"] != ""].copy()
    df["type"] = df["type"].fillna("").str.strip().str.upper()
    v = df["valid"].fillna("").str.strip().str.upper()
    df["valid"] = v.map({"FALSE": False, "TRUE": True}).astype(object)
    for c in "xyz":
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[cols].reset_index(drop=True)


def find_labels_file(edf_path: str | Path) -> Path | None:
    """Resolve the labels file for an EDF: meta.json('filename'==edf) -> same stem -> None."""
    edf_path = Path(edf_path)
    d = edf_path.parent
    for meta in sorted(d.glob("*.meta.json")):
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(m.get("filename", "")).strip() == edf_path.name and m.get("channel_labels"):
            cand = d / m["channel_labels"]
            if cand.exists():
                return cand
    stem = re.sub(r"\.edf$", "", edf_path.name, flags=re.I)
    cand = d / f"{stem}.labels.csv"
    return cand if cand.exists() else None


# ----------------------------------------------------------------------------- raw (MNE)
def open_raw(edf_path: str | Path, include: list[str] | None = None, preload: bool = False):
    """Open an EDF with MNE (lazy by default)."""
    import mne
    return mne.io.read_raw_edf(str(edf_path), include=include, preload=preload, verbose="error")


def read_annotations(edf_path: str | Path) -> pd.DataFrame:
    """EDF+ annotations as a DataFrame (onset/duration in s from file start)."""
    raw = open_raw(edf_path)
    a = raw.annotations
    return pd.DataFrame({
        "onset": np.asarray(a.onset, float),
        "duration": np.asarray(a.duration, float),
        "description": pd.Series([str(s) for s in a.description], dtype=str),
    })

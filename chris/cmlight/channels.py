"""Channel parsing, SEEG depth channel selection, and adjacent bipolar montage construction."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .io import normalize_label

_CONTACT_RE = re.compile(r"^(?P<shaft>.*?\D)(?P<num>\d+)$")
_NON_DEPTH = re.compile(
    r"^(Fp[12z]|F[3-9z]|F10|C[34z]|P[3-9z]|P10|T[3-9]|T10|O[12z]|A[12]|M[12]|Cz|Pz|Fz|Fpz|"
    r"ECG|EKG|EMG|LEMG\d*|REMG\d*|LT.*|RT.*|RESP.*|OSAT|PR|Pleth|SpO2?|TRIG|DC\d+|X\d+|"
    r"Patient ?Event|EDF ?Annotations|Event|Photic|\d+)$",
    re.I,
)


def parse_contact(name: str) -> tuple[str, int] | None:
    """'CMT12' -> ('CMT', 12); 'S1PI3' -> ('S1PI', 3); 'A-01' -> ('A', 1). None if unnumbered."""
    s = normalize_label(name).replace("-", "").replace("_", "")
    m = _CONTACT_RE.match(s)
    return (m.group("shaft"), int(m.group("num"))) if m else None


def is_depth_candidate(name: str) -> bool:
    return parse_contact(name) is not None and not _NON_DEPTH.match(normalize_label(name))


def select_depth_channels(edf_labels: list[str], labels_df: pd.DataFrame | None) -> pd.DataFrame:
    """Return a DataFrame of depth channels present in the EDF (edf_name, contact, shaft, number, valid)."""
    rows = []
    lab_map = {}
    if labels_df is not None and len(labels_df):
        for _, r in labels_df.iterrows():
            lab_map[normalize_label(r["pinbox"])] = r
            lab_map.setdefault(normalize_label(r["label"]), r)
    depth_types = ("SEEG", "IEEG", "ECOG", "DEPTH")
    for edf_name in edf_labels:
        key = normalize_label(edf_name)
        r = lab_map.get(key)
        typed_depth = False
        if r is not None:
            if r["type"] and r["type"] not in depth_types:
                continue
            typed_depth = r["type"] in depth_types
            contact = normalize_label(r["label"])
            valid = r["valid"]
        else:
            contact, valid = key, np.nan
        parsed = parse_contact(contact)
        if parsed is None or (not typed_depth and not is_depth_candidate(contact)):
            continue
        shaft, num = parsed
        rows.append(dict(
            edf_name=edf_name,
            contact=contact,
            shaft=shaft,
            number=num,
            valid=not (isinstance(valid, (bool, np.bool_)) and not valid),
        ))
    df = pd.DataFrame(rows, columns=["edf_name", "contact", "shaft", "number", "valid"])
    return df.drop_duplicates("contact").reset_index(drop=True)


def bipolar_pairs(channels: pd.DataFrame) -> pd.DataFrame:
    """Adjacent-contact bipolar pairs on the same shaft (n, n+1). Contact 1 is deepest."""
    rows = []
    for shaft, g in channels.groupby("shaft"):
        nums = dict(zip(g["number"], g["contact"]))
        for n in sorted(nums):
            if n + 1 in nums:
                a, b = nums[n], nums[n + 1]
                rows.append(dict(pair=f"{a}-{b}", contact_a=a, contact_b=b, shaft=shaft, number_a=n))
    return pd.DataFrame(rows, columns=["pair", "contact_a", "contact_b", "shaft", "number_a"])


def apply_bipolar(data: np.ndarray, ch_names: list[str], pairs: pd.DataFrame) -> np.ndarray:
    idx = {c: i for i, c in enumerate(ch_names)}
    return np.stack([data[idx[a]] - data[idx[b]] for a, b in zip(pairs["contact_a"], pairs["contact_b"])])

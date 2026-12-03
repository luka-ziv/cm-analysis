"""Contact localization: MNI coordinates -> AAL3 atlas label -> analysis region."""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_GROUPS = [
    (r"^Thal_", "Thalamus_other"),
    (r"^N_Acc", "VS_NAcc"),
    (r"^(Caudate|Putamen|Pallidum)", "Striatum_dorsal"),
    (r"^Hippocampus", "Hippocampus"),
    (r"^Amygdala", "Amygdala"),
    (r"^ParaHippocampal", "Parahippocampal"),
    (r"^Insula", "Insula"),
    (r"^(Cingulate|ACC_)", "Cingulate"),
    (r"^(Frontal|Precentral|Supp_Motor|Olfactory|Rectus|OFC|Rolandic)", "Frontal"),
    (r"^(Temporal|Heschl|Fusiform)", "Temporal"),
    (r"^(Parietal|Postcentral|SupraMarginal|Angular|Precuneus|Paracentral)", "Parietal"),
    (r"^(Occipital|Calcarine|Cuneus|Lingual)", "Occipital"),
    (r"^(Cerebellum|Vermis)", "Cerebellum"),
    (r"^(Red_N|SN_|VTA|LC_|Raphe)", "Brainstem"),
]


def region_group(atlas_label: str | None) -> str:
    if atlas_label is None or (isinstance(atlas_label, float) and np.isnan(atlas_label)):
        return "WM"
    for pat, grp in _GROUPS:
        if re.match(pat, atlas_label):
            return grp
    return "Other"


class Atlas:
    """Labelled NIfTI atlas with nearest-label-within-radius lookup in MNI mm."""

    def __init__(self, nii_path: str | Path, labels_txt: str | Path):
        img = nib.load(str(nii_path))
        self.data = np.asarray(img.dataobj).astype(np.int32)
        self.affine = img.affine
        self.inv = np.linalg.inv(img.affine)
        self.zooms = np.array(img.header.get_zooms()[:3], float)
        self.names: dict[int, str] = {}
        for line in Path(labels_txt).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                self.names[int(parts[0])] = parts[1]
        self._offsets: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def _sphere(self, radius_mm: float):
        if radius_mm not in self._offsets:
            r = np.ceil(radius_mm / self.zooms).astype(int)
            g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in r], indexing="ij"), -1).reshape(-1, 3)
            d = np.linalg.norm(g * self.zooms, axis=1)
            keep = d <= radius_mm
            order = np.argsort(d[keep], kind="stable")
            self._offsets[radius_mm] = (g[keep][order], d[keep][order])
        return self._offsets[radius_mm]

    def lookup(self, xyz, radius_mm: float = 0.0, name_filter: str | None = None):
        xyz = np.asarray(xyz, float)
        if not np.all(np.isfinite(xyz)):
            return None, np.nan
        c = np.round(self.inv[:3, :3] @ xyz + self.inv[:3, 3]).astype(int)
        offs, dists = self._sphere(float(radius_mm))
        vox = c + offs
        ok = np.all((vox >= 0) & (vox < self.data.shape), axis=1)
        vals = np.zeros(len(vox), np.int32)
        vals[ok] = self.data[vox[ok, 0], vox[ok, 1], vox[ok, 2]]
        for v, d in zip(vals, dists):
            if v == 0:
                continue
            name = self.names.get(int(v), f"label_{v}")
            if name_filter is None or re.match(name_filter, name):
                return name, float(d)
        return None, np.nan


@lru_cache(maxsize=2)
def load_atlas(nii_path: str, labels_txt: str) -> Atlas:
    return Atlas(nii_path, labels_txt)


def localize_contacts(
    contacts: pd.DataFrame,
    atlas: Atlas,
    loc_cfg: dict,
    rule_contacts: list[int],
) -> pd.DataFrame:
    """Assign atlas_label, atlas_dist, region, and loc_source to contacts with shaft/number/x/y/z."""
    cm_re = re.compile(loc_cfg["cm_shaft_regex"])
    vs_re = re.compile(loc_cfg["vs_shaft_regex"])
    out = contacts.copy()
    out["target"] = np.where(
        out["shaft"].map(lambda s: bool(cm_re.search(s))),
        "CM",
        np.where(out["shaft"].map(lambda s: bool(vs_re.search(s))), "VS", ""),
    )
    labels, dists, regions, sources = [], [], [], []
    for _, r in out.iterrows():
        xyz = (r.get("x"), r.get("y"), r.get("z"))
        if all(pd.notna(v) for v in xyz):
            if r["target"] == "CM":
                name, d = atlas.lookup(xyz, loc_cfg["thalamus_radius_mm"], name_filter=r"^Thal_")
                if name is not None:
                    labels.append(name); dists.append(d); regions.append("CM_candidate"); sources.append("atlas")
                    continue
            name, d = atlas.lookup(xyz, loc_cfg["gray_radius_mm"])
            labels.append(name); dists.append(d); regions.append(region_group(name)); sources.append("atlas")
        else:
            labels.append(None); dists.append(np.nan); sources.append("rule")
            if r["target"] == "CM" and r["number"] in rule_contacts:
                regions.append("CM")
            elif r["target"] == "VS" and r["number"] in rule_contacts:
                regions.append("VS_NAcc")
            else:
                regions.append("Unknown")
    out["atlas_label"], out["atlas_dist"], out["region"], out["loc_source"] = labels, dists, regions, sources
    n_cm = int(loc_cfg.get("cm_max_contacts", 2))
    for _, g in out[out["region"] == "CM_candidate"].groupby("shaft"):
        deepest = g.sort_values("number").index[:n_cm]
        out.loc[g.index, "region"] = "Thalamus_other"
        out.loc[deepest, "region"] = "CM"
    return out


def localize_pairs(pairs: pd.DataFrame, contacts: pd.DataFrame, atlas: Atlas, loc_cfg: dict) -> pd.DataFrame:
    """Assign region per bipolar pair: 'CM'/'VS_NAcc' if both endpoints match; else atlas at midpoint."""
    c = contacts.set_index("contact")
    rows = []
    for _, p in pairs.iterrows():
        a, b = c.loc[p["contact_a"]], c.loc[p["contact_b"]]
        mid = np.array([(a[k] + b[k]) / 2 for k in "xyz"], float)
        rec = dict(p)
        rec.update(
            x=mid[0], y=mid[1], z=mid[2], target=a["target"],
            region_a=a["region"], region_b=b["region"],
            loc_source="atlas" if np.all(np.isfinite(mid)) else "rule",
        )
        if a["region"] == b["region"] and a["region"] in ("CM", "VS_NAcc"):
            rec.update(region=a["region"], atlas_label=a["atlas_label"], atlas_dist=a["atlas_dist"])
            if a["loc_source"] == "curated" and b["loc_source"] == "curated":
                rec["loc_source"] = "curated"
        elif np.all(np.isfinite(mid)):
            name, d = atlas.lookup(mid, loc_cfg["gray_radius_mm"])
            rec.update(region=region_group(name), atlas_label=name, atlas_dist=d)
        else:
            same = a["region"] if a["region"] == b["region"] else "Unknown"
            rec.update(region=same, atlas_label=None, atlas_dist=np.nan)
        rows.append(rec)
    return pd.DataFrame(rows)


_PAIR_RE = re.compile(r"^\s*([A-Za-z0-9]*?[A-Za-z])(\d+)\s*-\s*([A-Za-z0-9]*?[A-Za-z])(\d+)\s*$")


def load_curated(cm_csv: Path | None, vs_csv: Path | None) -> pd.DataFrame:
    """Load curated CM/VS contact CSVs -> (patient, target, shaft, n_lo, n_hi)."""
    rows = []
    for path, col, target in [(cm_csv, "thalamic_contact", "CM"), (vs_csv, "vs_contact", "VS")]:
        if path is None or not Path(path).exists():
            continue
        df = pd.read_csv(path)
        if target == "CM" and "targeted_nucleus" in df:
            df = df[df["targeted_nucleus"].astype(str).str.upper() == "CM"]
        for _, r in df.iterrows():
            m = _PAIR_RE.match(str(r[col]))
            if not m or m.group(1) != m.group(3):
                log.warning("curated %s: cannot parse '%s' (%s)", target, r[col], r["seeg_id"])
                continue
            lo, hi = sorted((int(m.group(2)), int(m.group(4))))
            rows.append(dict(
                patient=str(r["seeg_id"]).replace("SEEG-", ""),
                target=target,
                shaft=m.group(1),
                n_lo=lo,
                n_hi=hi,
            ))
    return pd.DataFrame(rows, columns=["patient", "target", "shaft", "n_lo", "n_hi"]).drop_duplicates()


def curated_shaft_map(curated: pd.DataFrame, patient: str) -> dict[str, str]:
    c = curated[curated["patient"] == patient]
    return {t: g["shaft"].iloc[0] for t, g in c.groupby("target") if len(g) == 1}


def apply_curated(contacts: pd.DataFrame, curated: pd.DataFrame, patient: str, canonical: bool) -> pd.DataFrame:
    """Make curated contacts the authoritative CM/VS_NAcc labels for this patient."""
    cur = curated[curated["patient"] == patient]
    if cur.empty:
        return contacts
    out = contacts.copy()
    region_of = {"CM": "CM", "VS": "VS_NAcc"}
    for target, g in cur.groupby("target"):
        region = region_of[target]
        hit = pd.Series(False, index=out.index)
        for _, r in g.iterrows():
            shaft = target if canonical else r["shaft"]
            hit |= (out["shaft"] == shaft) & out["number"].between(r["n_lo"], r["n_hi"])
        if not hit.any():
            log.warning("%s: curated %s contacts not found; keeping rule-based labels", patient, target)
            continue
        demote = (out["region"] == region) & ~hit
        for i in out.index[demote]:
            lab = out.at[i, "atlas_label"]
            if isinstance(lab, str):
                out.at[i, "region"] = "Thalamus_other" if lab.startswith("Thal_") else region_group(lab)
            else:
                out.at[i, "region"] = "Unknown"
        out.loc[hit, "region"] = region
        out.loc[hit, "loc_source"] = "curated"
    return out


def apply_overrides(df: pd.DataFrame, override_csv: Path | None, name_col: str) -> pd.DataFrame:
    """Apply manual region overrides from CSV with columns: patient, name, region."""
    if override_csv is None or not override_csv.exists():
        return df
    ov = pd.read_csv(override_csv)
    df = df.copy()
    for _, r in ov.iterrows():
        m = (df["patient"] == r["patient"]) & (df[name_col] == r["name"])
        if m.any():
            df.loc[m, "region"] = r["region"]
            df.loc[m, "loc_source"] = "manual"
    return df

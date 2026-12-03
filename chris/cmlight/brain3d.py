"""Optional 3D cortical (fsaverage5) + cutaway thalamic CM surface visualization suite for Aims 1-3.

Gracefully skips with a clear message if optional 3D dependencies (`nilearn`, `scikit-image`) are absent.
"""
from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.ndimage  # noqa: E402

from .config import Config, get_norm_mode, norm_label
from .localize import load_atlas, region_group
from .plots import _savefig, metric_label
from .stats import CORTICAL_ORDER, SLEEP_STAGES, aim1_metrics

log = logging.getLogger(__name__)

SEQ_COLORS = ["#153759", "#2B5C8F", "#6BAED6", "#F2F1F0", "#FDB863", "#D95F02", "#7B112C"]
SEQ_CMAP = LinearSegmentedColormap.from_list("cmlight_seq", SEQ_COLORS)
THAL_NEUTRAL = (0.64, 0.69, 0.76)


def _lambert_shade(tris: np.ndarray, elev: float, azim: float, floor: float = 0.62) -> np.ndarray:
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    az_rad, el_rad = np.deg2rad(azim + 25.0), np.deg2rad(elev + 30.0)
    light = np.array([np.cos(el_rad) * np.cos(az_rad), np.cos(el_rad) * np.sin(az_rad), np.sin(el_rad)])
    return floor + (1.0 - floor) * np.abs(normals @ light)


def _cov_ellipsoid_tris(points: np.ndarray, n_sigma: float = 1.5, n_u: int = 32, n_v: int = 18) -> np.ndarray:
    center = points.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(points.T))
    radii = n_sigma * np.sqrt(np.maximum(eigvals, 1e-4))
    u, v = np.linspace(0.0, 2.0 * np.pi, n_u), np.linspace(0.0, np.pi, n_v)
    sphere = np.stack([np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v))], axis=-1).reshape(-1, 3)
    verts = center + (sphere * radii) @ eigvecs.T
    tris = []
    for i in range(n_u - 1):
        for j in range(n_v - 1):
            p00, p01 = verts[i * n_v + j], verts[i * n_v + j + 1]
            p10, p11 = verts[(i + 1) * n_v + j], verts[(i + 1) * n_v + j + 1]
            tris.extend([[p00, p10, p11], [p00, p11, p01]])
    arr = np.asarray(tris, dtype=float)
    return arr[np.linalg.norm(np.cross(arr[:, 1] - arr[:, 0], arr[:, 2] - arr[:, 0]), axis=1) > 1e-9]


def _add_cutaway_thalamus(ax, tris_thal, cm_groups, norm, cm_val: float, elev: float = 24.0, azim: float = -48.0,
                          thal_alpha: float = 0.20, ell_alpha: float = 0.95) -> None:
    ax.computed_zorder = False
    rgba_t = np.tile((*THAL_NEUTRAL, 1.0), (len(tris_thal), 1))
    rgba_t[:, :3] = np.clip(rgba_t[:, :3] * _lambert_shade(tris_thal, elev, azim)[:, None], 0.0, 1.0)
    rgba_t[:, 3] = thal_alpha
    ax.add_collection3d(Poly3DCollection(tris_thal, facecolors=rgba_t, edgecolors="none", linewidths=0.0, zorder=2))

    cm_rgba = np.array(SEQ_CMAP(norm(cm_val)))
    ell_list = [_cov_ellipsoid_tris(pts, n_sigma=1.5) for pts in cm_groups if len(pts) >= 4]
    if ell_list:
        ell_tris = np.concatenate(ell_list, axis=0)
        rgba_e = np.tile(cm_rgba, (len(ell_tris), 1))
        rgba_e[:, :3] = np.clip(rgba_e[:, :3] * _lambert_shade(ell_tris, elev, azim, floor=0.72)[:, None], 0.0, 1.0)
        rgba_e[:, 3] = ell_alpha
        ax.add_collection3d(Poly3DCollection(ell_tris, facecolors=rgba_e, edgecolors=rgba_e, linewidths=0.05, zorder=5))


def _set_thalamus_bounds(ax, v_thal_mni: np.ndarray, elev: float = 24.0, azim: float = -48.0, pad: float = 2.0) -> None:
    for fn, col in [(ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)]:
        fn(v_thal_mni[:, col].min() - pad, v_thal_mni[:, col].max() + pad)
    ax.set_box_aspect([v_thal_mni[:, c].ptp() for c in range(3)])
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def _draw_card(ax_bg, x0: float, y0: float, cw: float, ch: float, edge: str = "#CBD5E1", fill: str = "#FFFFFF", lw: float = 1.35) -> None:
    ax_bg.add_patch(FancyBboxPatch((x0, y0), cw, ch, boxstyle="round,pad=0.002,rounding_size=0.010",
                                   facecolor=fill, edgecolor=edge, linewidth=lw, zorder=1))


def _build_fsaverage_region_maps(cfg: Config, fsaverage) -> tuple[np.ndarray, np.ndarray]:
    from nilearn import datasets
    from nilearn.surface import load_surf_mesh

    atlas = load_atlas(str(cfg.path("atlas_nii")), str(cfg.path("atlas_labels")))
    mesh_lh, mesh_rh = load_surf_mesh(fsaverage["pial_left"]), load_surf_mesh(fsaverage["pial_right"])
    destrieux = datasets.fetch_atlas_surf_destrieux()
    d_labels = [lbl.decode("utf-8") if isinstance(lbl, bytes) else str(lbl) for lbl in destrieux["labels"]]

    def _map_lbl(lbl: str, xyz: np.ndarray) -> str:
        s = lbl.lower()
        if "unknown" in s or "medial_wall" in s:
            return "Medial_wall"
        if any(k in s for k in ("cingul", "pericallosal", "subcallosal")):
            return "Cingulate"
        if "insula" in s or "ins_lg" in s:
            return "Insula"
        if "parahip" in s:
            return "Parahippocampal"
        if any(k in s for k in ("occipital", "calcarine", "cuneus", "lingual")):
            return "Occipital"
        if any(k in s for k in ("pariet", "postcentral", "supramarg", "precuneus", "subparietal")):
            return "Parietal"
        if any(k in s for k in ("temp", "sts", "heschl", "fusiform", "planum", "transv")):
            return "Temporal"
        if any(k in s for k in ("front", "precentral", "central", "orbital", "rectus", "paracentral", "marginalis", "lat_fis-ant")):
            return "Frontal"
        grp = region_group(atlas.lookup(xyz, radius_mm=5.0)[0])
        return grp if grp in set(CORTICAL_ORDER) else "Frontal"

    reg_lh = np.empty(len(mesh_lh.coordinates), dtype=object)
    reg_rh = np.empty(len(mesh_rh.coordinates), dtype=object)
    for p_idx, lbl in enumerate(d_labels):
        for mask, mesh, out in [(destrieux["map_left"] == p_idx, mesh_lh, reg_lh), (destrieux["map_right"] == p_idx, mesh_rh, reg_rh)]:
            if mask.any():
                out[mask] = _map_lbl(lbl, mesh.coordinates[mask].mean(axis=0))
    return reg_lh, reg_rh


def _load_anatomy(cfg: Config) -> dict:
    from skimage.measure import marching_cubes

    ref_reg = cfg["stats"].get("reference_region", "CM")
    met_a1 = aim1_metrics(cfg)
    cm_xyz = met_a1.loc[met_a1["region"] == ref_reg, ["x", "y", "z"]].dropna().to_numpy(float) if not met_a1.empty else np.empty((0, 3))
    cm_lh = cm_xyz[cm_xyz[:, 0] < 0] if len(cm_xyz) else np.array([[-10.2, -19.2, 5.8]])
    cm_rh = cm_xyz[cm_xyz[:, 0] > 0] if len(cm_xyz) else np.array([[10.2, -19.2, 5.8]])

    img = nib.load(str(cfg.path("atlas_nii")))
    vol = np.asarray(img.dataobj).astype(np.int32)
    id_to_name = {
        int(parts[0]): parts[1]
        for line in cfg.path("atlas_labels").read_text(encoding="utf-8").splitlines()
        if len(parts := line.split()) >= 2 and parts[0].isdigit()
    }
    thal_ids = [vid for vid, vn in id_to_name.items() if vn.startswith("Thal_")]
    mask_thal = scipy.ndimage.gaussian_filter(np.isin(vol, thal_ids).astype(np.float32), sigma=1.0)
    v_vox, faces, _, _ = marching_cubes(mask_thal, level=0.45)
    v_mni = nib.affines.apply_affine(img.affine, v_vox)
    return dict(ref_reg=ref_reg, cm_lh=cm_lh, cm_rh=cm_rh, v_thal_mni=v_mni, tris_thal=v_mni[faces])


def _auto_scale(vals: list[float], metric: str, mode: str) -> tuple[float, float, list[float], str, str]:
    units = {
        "periodic_auc": ("log10 P×Hz", ".1f"),
        "n_peaks": ("peaks", ".1f"),
        "exponent": ("slope", ".2f"),
        "rms_hp100": ("WM-SD RMS" if mode == "wm_sd" else "norm RMS", ".3f"),
    }
    unit, fmt = units.get(metric, ("log10 P", ".2f"))
    arr = np.asarray([v for v in vals if np.isfinite(v)], float)
    if not len(arr):
        return 0.0, 1.0, [0.0, 0.5, 1.0], fmt, unit
    lo, hi = float(arr.min()), float(arr.max())
    pad = max((hi - lo) * 0.08, 1e-3)
    lo, hi = lo - pad, hi + pad
    nd = 3 if metric == "rms_hp100" else (1 if metric in ("periodic_auc", "n_peaks") else 2)
    ticks = [round(v, nd) for v in np.linspace(lo, hi, 4)]
    return lo, hi, ticks, fmt, unit


def _draw_anatomical_key(fig, ax_bg, x0, y0, cw, ch, mesh_lh, mesh_rh, anat, subtitle: str, legend_txt: str) -> None:
    _draw_card(ax_bg, x0, y0, cw, ch, edge="#94A3B8", fill="#F1F5F9")
    fig.text(x0 + cw / 2, y0 + ch - 0.025, "3D Anatomical Key", ha="center", va="center", fontsize=14.5, fontweight="bold")
    fig.text(x0 + cw / 2, y0 + ch - 0.056, subtitle, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#334155")
    ax_k = fig.add_axes([x0 - 0.004, y0 + 0.105, cw + 0.008, ch - 0.168], projection="3d", zorder=5)
    ax_k.set_facecolor("none"); ax_k.computed_zorder = False
    for m_cort in (mesh_lh, mesh_rh):
        c_rgba = np.tile([0.62, 0.66, 0.72, 0.08], (len(m_cort.faces), 1))
        ax_k.add_collection3d(Poly3DCollection(m_cort.coordinates[m_cort.faces], facecolors=c_rgba, edgecolors="none", zorder=1))
    _add_cutaway_thalamus(ax_k, anat["tris_thal"], [anat["cm_lh"], anat["cm_rh"]], Normalize(0, 1), 0.12, elev=20.0, azim=-55.0)
    ax_k.set_xlim(-64, 64); ax_k.set_ylim(-94, 64); ax_k.set_zlim(-40, 72); ax_k.set_box_aspect([128, 158, 112])
    ax_k.view_init(elev=20.0, azim=-55.0); ax_k.set_axis_off()
    fig.text(x0 + cw / 2, y0 + 0.062, legend_txt, ha="center", va="center", fontsize=9.4, fontweight="bold",
             linespacing=1.38, bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E1"))


def _render_aim1_3d(cfg: Config, fsaverage, reg_lh, mesh_lh, mesh_rh, anat: dict) -> None:
    from nilearn import plotting

    p_sum = cfg.deriv("stats", "aim1_region_summary.csv", mkdir=False)
    p_st = cfg.deriv("stats", "aim1_cm_vs_rest.csv", mkdir=False)
    if not p_sum.exists() or not p_st.exists():
        return
    reg_sum = pd.read_csv(p_sum)
    cm_stats = pd.read_csv(p_st).set_index("metric")
    metrics = [m for m in cfg["stats"]["primary_metrics"] if f"{m}_mean" in reg_sum.columns and m in cm_stats.index][:8]
    mode = get_norm_mode(cfg)
    ref = anat["ref_reg"]
    n_pat = int(reg_sum.loc[reg_sum["region"] == ref, "n_patients"].iloc[0])
    n_cm = int(reg_sum.loc[reg_sum["region"] == ref, "n_pairs"].iloc[0])
    n_ctx = int(reg_sum.loc[reg_sum["region"].isin(CORTICAL_ORDER), "n_pairs"].sum())

    fig = plt.figure(figsize=(25.5, 11.8), dpi=300, facecolor="white")
    ax_bg = fig.add_axes([0, 0, 1, 1], zorder=-10); ax_bg.set_axis_off()
    cw, ch = 0.183, 0.415
    xs = [0.018 + c * (cw + 0.0115) for c in range(5)]
    ys = [0.470, 0.026]

    _draw_anatomical_key(fig, ax_bg, xs[0], ys[0], cw, ch, mesh_lh, mesh_rh, anat,
                         "Same Color Scale Within Every Metric Tile",
                         "Left: fsaverage5 Cortical Lobes\nRight: Glass Thalamus + 1.5-SD CM\n▼ on Scale: CM Mean (* FDR<0.05)")
    _draw_card(ax_bg, xs[0], ys[1], cw, ch, edge="#CBD5E1", fill="#F8FAFC")
    fig.text(xs[0] + cw / 2, ys[1] + ch - 0.032, "Metrics & Statistical Key", ha="center", va="center", fontsize=13.5, fontweight="bold")
    fig.text(xs[0] + 0.012, ys[1] + ch - 0.075,
             f"Cohort: N={n_pat} Awake Patients\nPairs: {n_cm} CM | {n_ctx:,} Cortical\n\n"
             f"Normalization: {norm_label(mode)}\nBlue border: * p_FDR < 0.05 (LMM & W)",
             ha="left", va="top", fontsize=10.2, color="#1E293B", linespacing=1.45)

    for idx, m in enumerate(metrics):
        row, col = divmod(idx, 4)
        x0, y0 = xs[col + 1], ys[row]
        vdict = dict(zip(reg_sum["region"], reg_sum[f"{m}_mean"]))
        cm_v = float(vdict[ref])
        cvals = [float(vdict[r]) for r in CORTICAL_ORDER if r in vdict]
        vmin, vmax, ticks, fmt, unit = _auto_scale(cvals + [cm_v], m, mode)
        norm_m = Normalize(vmin, vmax)
        st = cm_stats.loc[m]
        sig = float(st["p_lmm_fdr"]) < 0.05 and float(st["p_wilcoxon_fdr"]) < 0.05
        _draw_card(ax_bg, x0, y0, cw, ch, edge="#93C5FD" if sig else "#CBD5E1", fill="#FFFFFF", lw=1.7 if sig else 1.35)
        fig.text(x0 + cw / 2, y0 + ch - 0.025, metric_label(m), ha="center", va="center", fontsize=14.0, fontweight="bold")
        fig.text(x0 + cw / 2, y0 + ch - 0.057,
                 f"CM={cm_v:{fmt}} vs Lobes={min(cvals):{fmt}}–{max(cvals):{fmt}} | dz={st['cohen_dz']:+.2f}{'*' if sig else ' (ns)'}",
                 ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0369A1" if sig else "#475569")

        stat_lh = np.array([vdict.get(r, np.nan) for r in reg_lh], float)
        ax_c = fig.add_axes([x0 + 0.002, y0 + 0.092, cw * 0.56, ch - 0.168], projection="3d", zorder=5)
        ax_c.set_facecolor("none")
        plotting.plot_surf(fsaverage["pial_left"], surf_map=stat_lh, hemi="left", view="lateral",
                           bg_map=fsaverage["sulc_left"], bg_on_data=True, axes=ax_c, figure=fig,
                           cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, colorbar=False)
        ax_t = fig.add_axes([x0 + cw * 0.535, y0 + 0.098, cw * 0.455, ch - 0.178], projection="3d", zorder=5)
        ax_t.set_facecolor("none")
        _add_cutaway_thalamus(ax_t, anat["tris_thal"], [anat["cm_lh"], anat["cm_rh"]], norm_m, cm_v)
        _set_thalamus_bounds(ax_t, anat["v_thal_mni"])

        cbar_ax = fig.add_axes([x0 + 0.022, y0 + 0.050, cw - 0.044, 0.019], zorder=5)
        sm = ScalarMappable(norm=norm_m, cmap=SEQ_CMAP); sm.set_array([])
        cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal"); cb.set_ticks(ticks)
        cb.ax.plot([cm_v], [1.30], marker="v", markersize=7.5, color="#00B4D8", markeredgecolor="#0F172A", clip_on=False)
        fig.text(x0 + cw / 2, y0 + 0.012, unit, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#475569")

    fig.suptitle(f"Aim 1 (N={n_pat} Awake, {norm_label(mode)}): Outer Cortex vs. Deep Thalamic CM", fontsize=19.0, fontweight="bold", y=0.968)
    _savefig(fig, cfg, "aim1_3d_cortex_vs_cm_all_metrics", dpi=300)


def _render_aim2_3d(cfg: Config, fsaverage, reg_lh, mesh_lh, mesh_rh, anat: dict) -> None:
    from nilearn import plotting

    p_pm = cfg.deriv("stats", "aim2_patient_means.csv", mkdir=False)
    p_lmm = cfg.deriv("stats", "aim2_lmm.csv", mkdir=False)
    if not p_pm.exists() or not p_lmm.exists():
        return
    a2_pm, a2_lmm = pd.read_csv(p_pm), pd.read_csv(p_lmm)
    reg_st = a2_pm.groupby(["state", "region2"]).mean(numeric_only=True)
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in reg_st.columns][:8]
    mode = get_norm_mode(cfg)
    n_pats = int(a2_pm["patient"].nunique())
    state_defs = [("Pre-Emergence", "Pre (Anes.)"), ("Post-Emergence", "Post (PACU)"), ("Awake", "Awake (EMU)")]

    fig = plt.figure(figsize=(25.5, 12.4), dpi=300, facecolor="white")
    ax_bg = fig.add_axes([0, 0, 1, 1], zorder=-10); ax_bg.set_axis_off()
    cw, ch = 0.183, 0.415
    xs = [0.018 + c * (cw + 0.0115) for c in range(5)]
    ys = [0.470, 0.026]

    _draw_anatomical_key(fig, ax_bg, xs[0], ys[0], cw, ch, mesh_lh, mesh_rh, anat,
                         "Left→Right: Pre (ANES) | Post (PACU) | Awake",
                         "Top: fsaverage5 Cortical Lobes\nBottom: Glass Thalamus + 1.5-SD CM\nSame Scale per Card (* LMM Int p<0.05)")
    _draw_card(ax_bg, xs[0], ys[1], cw, ch, edge="#CBD5E1", fill="#F8FAFC")
    fig.text(xs[0] + cw / 2, ys[1] + ch - 0.032, "Metrics & Sampling Key", ha="center", va="center", fontsize=13.5, fontweight="bold")
    fig.text(xs[0] + 0.012, ys[1] + ch - 0.075,
             f"Aim 2 Cohort: N={n_pats} Patients\nNormalization: {norm_label(mode)}\n\nRed border: * Fr/Tp LMM Int p < 0.05",
             ha="left", va="top", fontsize=10.0, color="#1E293B", linespacing=1.42)

    for idx, m in enumerate(metrics):
        row, col = divmod(idx, 4)
        x0, y0 = xs[col + 1], ys[row]
        vals = [float(reg_st.loc[(st, r), m]) for st, _ in state_defs for r in ("CM", *CORTICAL_ORDER)
                if (st, r) in reg_st.index and pd.notna(reg_st.loc[(st, r), m])]
        vmin, vmax, ticks, fmt, unit = _auto_scale(vals, m, mode)
        norm_m = Normalize(vmin, vmax)
        lmm_m = a2_lmm[(a2_lmm["metric"] == m) & a2_lmm["term"].str.contains(":", regex=False) & a2_lmm["comparator"].isin(["Frontal", "Temporal"])]
        sig = (float(lmm_m["p"].min()) < 0.05) if len(lmm_m) else False
        _draw_card(ax_bg, x0, y0, cw, ch, edge="#DC2626" if sig else "#CBD5E1", lw=1.8 if sig else 1.3)
        fig.text(x0 + cw / 2, y0 + ch - 0.022, metric_label(m), ha="center", va="center", fontsize=13.8, fontweight="bold",
                 color="#991B1B" if sig else "#0F172A")
        int_parts = [
            f"{sc} Int p={lmm_m[lmm_m['comparator'] == cn]['p'].min():.3f}{'*' if lmm_m[lmm_m['comparator'] == cn]['p'].min() < 0.05 else ''}"
            for cn, sc in [("Frontal", "Fr"), ("Temporal", "Tp")] if (lmm_m["comparator"] == cn).any()
        ]
        fig.text(x0 + cw / 2, y0 + ch - 0.050, "  |  ".join(int_parts), ha="center", va="center", fontsize=9.2,
                 fontweight="bold", color="#B91C1C" if sig else "#475569")

        step_w = (cw - 0.008) / 3.0
        for s_idx, (st_name, st_tag) in enumerate(state_defs):
            sx0 = x0 + 0.004 + s_idx * step_w
            cm_v = float(reg_st.loc[(st_name, "CM"), m]) if (st_name, "CM") in reg_st.index else np.nan
            fr_v = float(reg_st.loc[(st_name, "Frontal"), m]) if (st_name, "Frontal") in reg_st.index else np.nan
            tp_v = float(reg_st.loc[(st_name, "Temporal"), m]) if (st_name, "Temporal") in reg_st.index else np.nan
            fig.text(sx0 + step_w / 2, y0 + ch - 0.088, f"{st_tag}\nF {fr_v:{fmt}} | T {tp_v:{fmt}}\nCM {cm_v:{fmt}}",
                     ha="center", va="center", fontsize=8.3, fontweight="bold", linespacing=1.16)
            stat_lh = np.array([float(reg_st.loc[(st_name, r), m]) if (st_name, r) in reg_st.index else np.nan for r in reg_lh], float)
            ax_c = fig.add_axes([sx0 - 0.004, y0 + 0.162, step_w + 0.008, 0.145], projection="3d", zorder=5)
            ax_c.set_facecolor("none")
            plotting.plot_surf(fsaverage["pial_left"], surf_map=stat_lh, hemi="left", view="lateral",
                               bg_map=fsaverage["sulc_left"], bg_on_data=True, axes=ax_c, figure=fig,
                               cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, colorbar=False)
            ax_s = fig.add_axes([sx0, y0 + 0.058, step_w, 0.125], projection="3d", zorder=5)
            ax_s.set_facecolor("none")
            _add_cutaway_thalamus(ax_s, anat["tris_thal"], [anat["cm_lh"], anat["cm_rh"]], norm_m, cm_v)
            _set_thalamus_bounds(ax_s, anat["v_thal_mni"])

        cbar_ax = fig.add_axes([x0 + 0.022, y0 + 0.038, cw - 0.044, 0.016], zorder=5)
        sm = ScalarMappable(norm=norm_m, cmap=SEQ_CMAP); sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, orientation="horizontal").set_ticks(ticks)
        fig.text(x0 + cw / 2, y0 + 0.009, unit, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#475569")

    fig.suptitle(f"Aim 2 (N={n_pats}, {norm_label(mode)}): Pre-Emergence → Post-Emergence → Awake", fontsize=19.0, fontweight="bold", y=0.968)
    _savefig(fig, cfg, "aim2_3d_anesthesia_emergence_brain_map", dpi=300)


def _render_aim3_3d(cfg: Config, fsaverage, reg_lh, mesh_lh, mesh_rh, anat: dict) -> None:
    from nilearn import plotting

    p_sum = cfg.deriv("sleep", "sleep_specificity_summary.csv", mkdir=False)
    p_st = cfg.deriv("sleep", "sleep_specificity_stats.csv", mkdir=False)
    if not p_sum.exists() or not p_st.exists():
        return
    df_sum, st_df = pd.read_csv(p_sum), pd.read_csv(p_st)
    n_pats = int(df_sum["patient"].nunique())
    pm = df_sum.groupby(["stage", "cls"]).mean(numeric_only=True)
    st_ctx = st_df[st_df["contrast"] == "CM vs Cortex"].copy()
    stages = [s for s in SLEEP_STAGES if (s, "CM") in pm.index]
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in pm.columns][:8]
    mode = get_norm_mode(cfg)
    short_map = {"WAKE": "W", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "R"}

    fig = plt.figure(figsize=(25.5, 12.4), dpi=300, facecolor="white")
    ax_bg = fig.add_axes([0, 0, 1, 1], zorder=-10); ax_bg.set_axis_off()
    cw, ch = 0.183, 0.415
    xs = [0.018 + c * (cw + 0.0115) for c in range(5)]
    ys = [0.470, 0.026]

    _draw_anatomical_key(fig, ax_bg, xs[0], ys[0], cw, ch, mesh_lh, mesh_rh, anat,
                         "Left→Right: " + " | ".join(stages),
                         "Top: fsaverage5 Cortical Lobes\nBottom: Glass Thalamus + 1.5-SD CM\nSame Scale per Card (* W p<0.05)")
    _draw_card(ax_bg, xs[0], ys[1], cw, ch, edge="#CBD5E1", fill="#F8FAFC")
    fig.text(xs[0] + cw / 2, ys[1] + ch - 0.032, "Metrics & Cohort Key", ha="center", va="center", fontsize=12.5, fontweight="bold")
    fig.text(xs[0] + 0.012, ys[1] + ch - 0.072,
             f"Overnight Sleep Cohort: N={n_pats}\nNormalization: {norm_label(mode)}\n\nBlue border: any stage W p < 0.05",
             ha="left", va="top", fontsize=9.8, color="#334155", linespacing=1.42)

    n_st = len(stages)
    for idx, m in enumerate(metrics):
        row, col = divmod(idx, 4)
        x0, y0 = xs[col + 1], ys[row]
        vals = [float(pm.loc[(st, r), m]) for st in stages for r in ("CM", *CORTICAL_ORDER) if (st, r) in pm.index]
        vmin, vmax, ticks, fmt, unit = _auto_scale(vals, m, mode)
        norm_m = Normalize(vmin, vmax)
        m_st = st_ctx[st_ctx["metric"] == m].set_index("stage")
        parts, any_sig = [], False
        for st in stages:
            if st in m_st.index:
                r_st = m_st.loc[st]
                sig = float(r_st["p_wilcoxon"]) < 0.05
                any_sig = any_sig or sig
                parts.append(f"{short_map[st]} {r_st['cohen_dz']:+.2f}{'*' if sig else ''}")
        _draw_card(ax_bg, x0, y0, cw, ch, edge="#93C5FD" if any_sig else "#CBD5E1", lw=1.7 if any_sig else 1.35)
        fig.text(x0 + cw / 2, y0 + ch - 0.022, metric_label(m), ha="center", va="center", fontsize=12.6, fontweight="bold")
        fig.text(x0 + cw / 2, y0 + ch - 0.050, "dz: " + " | ".join(parts), ha="center", va="center",
                 fontsize=6.6, fontweight="bold", color="#0369A1" if any_sig else "#475569")

        step_w = (cw - 0.008) / float(max(n_st, 1))
        for s_idx, st in enumerate(stages):
            lvals = [float(pm.loc[(st, r), m]) for r in CORTICAL_ORDER if (st, r) in pm.index]
            ctx_v = float(np.mean(lvals)) if lvals else np.nan
            cm_v = float(pm.loc[(st, "CM"), m])
            sx_mid = x0 + 0.004 + (s_idx + 0.5) * step_w
            fig.text(sx_mid, y0 + ch - 0.091, f"{st}\nCx {ctx_v:{fmt}}\nCM {cm_v:{fmt}}",
                     ha="center", va="center", fontsize=6.4, fontweight="bold", linespacing=1.18)
            stat_lh = np.array([float(pm.loc[(st, r), m]) if (st, r) in pm.index else np.nan for r in reg_lh], float)
            ax_c = fig.add_axes([sx_mid - 0.023, y0 + 0.170, 0.046, 0.112], projection="3d", zorder=5)
            ax_c.set_facecolor("none")
            plotting.plot_surf(fsaverage["pial_left"], surf_map=stat_lh, hemi="left", view="lateral",
                               bg_map=fsaverage["sulc_left"], bg_on_data=True, axes=ax_c, figure=fig,
                               cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, colorbar=False)
            ax_s = fig.add_axes([sx_mid - 0.021, y0 + 0.060, 0.042, 0.100], projection="3d", zorder=5)
            ax_s.set_facecolor("none")
            _add_cutaway_thalamus(ax_s, anat["tris_thal"], [anat["cm_lh"], anat["cm_rh"]], norm_m, cm_v)
            _set_thalamus_bounds(ax_s, anat["v_thal_mni"])

        cbar_ax = fig.add_axes([x0 + 0.022, y0 + 0.036, cw - 0.044, 0.016], zorder=5)
        sm = ScalarMappable(norm=norm_m, cmap=SEQ_CMAP); sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, orientation="horizontal").set_ticks(ticks)
        fig.text(x0 + cw / 2, y0 + 0.009, unit, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#475569")

    fig.suptitle(f"Aim 3 (N={n_pats} Overnight Sleep, {norm_label(mode)}): Cortex vs. Deep Thalamic CM", fontsize=19.0, fontweight="bold", y=0.968)
    _savefig(fig, cfg, "aim3_3d_sleep_stages_brain_map", dpi=300)


def render_all(cfg: Config, aims: tuple[int, ...] = (1, 2, 3)) -> None:
    """Render all requested 3D brain surface figures (gracefully skipped if nilearn/skimage unavailable)."""
    try:
        from nilearn import datasets
        from nilearn.surface import load_surf_mesh
        from skimage.measure import marching_cubes  # noqa: F401
    except ImportError as e:
        log.warning("Skipping optional 3D brain maps (missing dependency: %s)", e)
        return

    fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
    reg_lh, _ = _build_fsaverage_region_maps(cfg, fsaverage)
    mesh_lh, mesh_rh = load_surf_mesh(fsaverage["pial_left"]), load_surf_mesh(fsaverage["pial_right"])
    anat = _load_anatomy(cfg)

    if 1 in aims:
        _render_aim1_3d(cfg, fsaverage, reg_lh, mesh_lh, mesh_rh, anat)
    if 2 in aims:
        _render_aim2_3d(cfg, fsaverage, reg_lh, mesh_lh, mesh_rh, anat)
    if 3 in aims:
        _render_aim3_3d(cfg, fsaverage, reg_lh, mesh_lh, mesh_rh, anat)

"""Unified 2D publication figures for Aims 1, 2, and 3 (plus localization & fit QC)."""
from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats as ss  # noqa: E402

from .config import Config, get_norm_mode, norm_label

log = logging.getLogger(__name__)

REGION_ORDER = ["CM", "Frontal", "Parietal", "Temporal", "Occipital", "Insula", "Cingulate"]
CM_COLOR = "#d62728"
LOBE_COLORS = {
    "CM": CM_COLOR,
    "Frontal": "#1f77b4",
    "Parietal": "#2ca02c",
    "Temporal": "#ff7f0e",
    "Occipital": "#9467bd",
    "Insula": "#17becf",
    "Cingulate": "#8c564b",
}
METRIC_LABELS = {
    "periodic_auc": "Periodic AUC (1–45 Hz)",
    "pp_theta": "Theta Power (4–8 Hz)",
    "pp_alpha": "Alpha Power (8–13 Hz)",
    "pp_beta": "Beta Power (13–30 Hz)",
    "max_peak_pw": "Max Peak Amp. (log10 P)",
    "exponent": "Aperiodic 1/f Exponent",
    "n_peaks": "Number of Spectral Peaks",
    "rms_hp100": "100 Hz HP RMS (100–450 Hz)",
}
METRIC_LABELS_WRAP = {
    "periodic_auc": "Periodic AUC\n(1–45 Hz)",
    "pp_theta": "Theta Power\n(4–8 Hz)",
    "pp_alpha": "Alpha Power\n(8–13 Hz)",
    "pp_beta": "Beta Power\n(13–30 Hz)",
    "max_peak_pw": "Max Peak Amp.\n(log10 P)",
    "exponent": "Aperiodic 1/f\nExponent",
    "n_peaks": "Number of\nSpectral Peaks",
    "rms_hp100": "100 Hz HP RMS\n(100–450 Hz)",
}
DEFAULT_PRIMARY_METRICS = list(METRIC_LABELS.keys())

sns.set_theme(context="paper", style="ticks", font_scale=1.1)


def metric_label(metric: str, wrap: bool = False) -> str:
    return (METRIC_LABELS_WRAP if wrap else METRIC_LABELS).get(metric, metric)


def _palette(regions):
    return {r: LOBE_COLORS.get(r, (0.5, 0.5, 0.5)) for r in regions}


def _savefig(fig, cfg: Config, name: str, dpi: int = 250) -> None:
    p = cfg.fig_dir() / f"{name}.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    log.info("figure %s", p.name)


def _load_models(cfg: Config, metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = metrics.assign(_fstate=metrics["state_orig"] if "state_orig" in metrics else metrics["state"])
    for (rec, fst, st), g in metrics.groupby(["rec_id", "_fstate", "state"]):
        f = cfg.deriv("specparam", f"{rec}__{fst}_model.npz", mkdir=False)
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=False)
        idx = {str(p): i for i, p in enumerate(d["pairs"])}
        for _, r in g.iterrows():
            i = idx.get(str(r["pair"]))
            if i is None:
                continue
            rows.append(dict(
                rec_id=rec, state=st, pair=str(r["pair"]), patient=r["patient"],
                region=r.get("region2", r["region"]),
                freqs=d["freqs"], log_power=d["log_power"][i],
                aperiodic=d["aperiodic"][i],
                flat=d["log_power"][i] - d["aperiodic"][i],
                periodic=d["periodic"][i],
            ))
    return pd.DataFrame(rows)


def _patient_mean_curves(models: pd.DataFrame, key: str, by: list[str]):
    out = {}
    for grp, g in models.groupby(by):
        pm = [np.nanmean(np.stack(gg[key].values), axis=0) for _, gg in g.groupby("patient")]
        arr = np.stack(pm)
        sem = np.nanstd(arr, 0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else np.zeros(arr.shape[1])
        out[grp] = (g["freqs"].iloc[0], np.nanmean(arr, 0), sem, len(arr))
    return out


def _aim1_region_classes(met: pd.DataFrame, labels=tuple(REGION_ORDER)) -> pd.DataFrame:
    d = met[met["region"].isin(labels)].copy()
    d["cls"] = d["region"]
    return d[d["patient"].isin(d.loc[d["cls"] == "CM", "patient"])].copy()


def _plot_specificity_panel(
    ax,
    wide: pd.DataFrame,
    order: list[str],
    *,
    show_xticks: bool = True,
    tick_fs: float = 10.2,
    line_lw: float = 0.9,
    marker_ms: float = 3.5,
    cm_s: float = 84.0,
    badge_cm_vs_ctx: bool = False,
    badge_fs: float = 9.0,
    show_n_if_lt: int | None = None,
) -> None:
    w = wide.reindex(columns=order)
    for _, row in w.iterrows():
        vals = row.values.astype(float)
        idx = np.where(np.isfinite(vals))[0]
        if len(idx) >= 2:
            ax.plot(idx, vals[idx], color="0.60", lw=line_lw, alpha=0.55, marker="o", ms=marker_ms)
    mean_vals = w.mean(axis=0).values.astype(float)
    valid_m = np.where(np.isfinite(mean_vals))[0]
    if len(valid_m) >= 1:
        ax.plot(valid_m, mean_vals[valid_m], color="k", lw=2.6, marker="s", ms=5.8, zorder=5)
    if "CM" in w and pd.notna(w["CM"].mean()):
        ax.scatter([0], [w["CM"].mean()], color=CM_COLOR, s=cm_s, zorder=6, edgecolors="white", linewidths=0.7)
    ax.set_xlim(-0.4, len(order) - 0.6)
    ax.set_xticks(range(len(order)), order if show_xticks else [""] * len(order), fontsize=tick_fs, rotation=34, ha="right")
    ax.tick_params(axis="y", labelsize=tick_fs)
    ax.grid(axis="y", alpha=0.22, lw=0.7)

    if badge_cm_vs_ctx:
        ax.margins(y=0.20)
        y_lo, y_hi = ax.get_ylim()
        span = max(y_hi - y_lo, 1e-6)
        ax.set_ylim(y_lo, y_hi + 0.24 * span)
        cort_cols = [c for c in order[1:] if c in w.columns]
        if "CM" in w.columns and cort_cols:
            paired = pd.DataFrame({"CM": w["CM"], "Cortex": w[cort_cols].mean(axis=1)}).dropna()
            if len(paired) >= 3:
                d = (paired["CM"] - paired["Cortex"]).values
                dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0
                p = float(ss.wilcoxon(d).pvalue) if not np.allclose(d, 0) else 1.0
                sig = p < 0.05
                p_txt = f"p={p:.3f}" if p >= 0.001 else "p<0.001"
                n_tag = f" [n={len(paired)}]" if (show_n_if_lt is not None and len(paired) < show_n_if_lt) else ""
                ax.text(
                    0.5, 0.965, f"CM–Ctx{n_tag}: $d_z$={dz:+.2f} ({p_txt}{'*' if sig else ''})",
                    transform=ax.transAxes, ha="center", va="top", fontsize=badge_fs,
                    fontweight="bold" if sig else "normal",
                    color="#991B1B" if sig else "#1E293B",
                    bbox=dict(
                        boxstyle="round,pad=0.20",
                        fc="#FEF2F2" if sig else "#F8FAFC",
                        ec="#DC2626" if sig else "#CBD5E1",
                        lw=1.05 if sig else 0.85,
                        alpha=0.95,
                    ),
                )


# ============================================================================= Aim 1
def fig_aim1_spectra(cfg: Config, met: pd.DataFrame) -> None:
    d = _aim1_region_classes(met)
    d["region"] = d["cls"]
    models = _load_models(cfg, d)
    if models.empty:
        return
    mode = get_norm_mode(cfg)
    ylab_raw = f"log10 Power ({norm_label(mode)})" if mode != "none" else "log10 Power"

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))
    for key, ax, ylab in [("log_power", axes[0], ylab_raw), ("flat", axes[1], "Aperiodic-Adjusted log10 Power")]:
        curves = _patient_mean_curves(models, key, ["region"])
        for r in REGION_ORDER:
            k = (r,) if (r,) in curves else r
            if k not in curves:
                continue
            f, m, s, n = curves[k]
            ax.plot(f, m, color=LOBE_COLORS[r], lw=3.5 if r == "CM" else 2.3, label=f"{r} (n={n})", zorder=10 if r == "CM" else 4)
            ax.fill_between(f, m - s, m + s, color=LOBE_COLORS[r], alpha=0.20 if r == "CM" else 0.09, lw=0)
        ax.set_xlim(1, 45)
        ax.set_xlabel("Frequency (Hz)", fontsize=14.0, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=14.0, fontweight="bold")
        ax.grid(axis="y", alpha=0.22, lw=0.7)
        if key == "flat":
            ax.axhline(0, color="0.2", lw=0.9, ls=":")
            for b_x in (4, 8, 13, 30):
                ax.axvline(b_x, color="0.72", lw=0.9, ls="--", zorder=0)
            for bx0, bx1, blbl in [(4, 8, "θ"), (8, 13, "α"), (13, 30, "β")]:
                ax.axvspan(bx0, bx1, color="#F1F5F9", alpha=0.65 if blbl == "α" else 0.35, zorder=0)
                ax.text((bx0 + bx1) / 2, 0.94, blbl, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=13.0, fontweight="bold", color="#334155")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=4,
               fontsize=12.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    axes[0].set_title("A. Full Power Spectra (1–45 Hz)", fontsize=15.0, fontweight="bold", pad=10)
    axes[1].set_title("B. Periodic Component (1/f Removed)", fontsize=15.0, fontweight="bold", pad=10)
    fig.suptitle("Aim 1 Awake Spectra: CM vs. Cortical Lobes", fontsize=17.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.82], w_pad=2.2)
    sns.despine(fig)
    _savefig(fig, cfg, "aim1_region_spectra", dpi=300)


def fig_aim1_exemplar_psds(cfg: Config, met: pd.DataFrame) -> None:
    """Single-subject sanity-check PSD grids for configured exemplar patients (or top-coverage subjects)."""
    from matplotlib.ticker import ScalarFormatter

    d = _aim1_region_classes(met)
    if d.empty:
        return
    requested = cfg.get("plotting", {}).get("exemplar_patients")
    if requested:
        patients = [p for p in requested if p in set(d["patient"])]
    else:
        cov = d.groupby("patient")["region"].nunique().sort_values(ascending=False)
        patients = list(cov.index[:4])
    if not patients:
        return

    d = d[d["patient"].isin(patients)].copy()
    models = _load_models(cfg, d)
    if models.empty:
        return
    meta = d[["rec_id", "pair", "n_epochs", "exponent", "r2", "periodic_auc", "max_peak_pw"]].drop_duplicates(["rec_id", "pair"])
    df = models.merge(meta, on=["rec_id", "pair"], how="left")

    ticks = [1, 2, 4, 8, 13, 30, 45]
    mode = get_norm_mode(cfg)
    ylab = f"log10 Power ({norm_label(mode)})" if mode != "none" else "log10 Power"

    for pat in patients:
        sub_p = df[df["patient"] == pat]
        if sub_p.empty:
            continue
        all_lp = np.concatenate(sub_p["log_power"].values)
        y_lo, y_hi = float(np.nanpercentile(all_lp, 0.2)) - 0.18, float(np.nanmax(all_lp)) + 0.28
        fig, axes = plt.subplots(2, 4, figsize=(22.0, 10.6))
        axes_flat = axes.ravel()
        exemplar_flats = {}

        for ax_idx, reg in enumerate(REGION_ORDER):
            ax = axes_flat[ax_idx]
            g = sub_p[sub_p["region"] == reg].reset_index(drop=True)
            if g.empty:
                ax.text(0.5, 0.5, f"{reg}\n(no QC-ok pairs)", transform=ax.transAxes, ha="center", va="center", color="0.45")
                ax.set_axis_off()
                continue
            freqs = g["freqs"].iloc[0]
            ex = g.iloc[int((g["periodic_auc"] - float(g["periodic_auc"].median())).abs().idxmin())]
            exemplar_flats[reg] = (freqs, ex["flat"], ex["pair"])

            for _, row in g.iterrows():
                ax.plot(freqs, row["log_power"], color="0.62", lw=0.8, alpha=0.35)
            if len(g) > 1:
                ax.plot(freqs, np.nanmean(np.stack(g["log_power"].values), axis=0), color="#334155", ls="-.", lw=1.9, label=f"Mean (n={len(g)})")
            ax.plot(freqs, ex["log_power"], color=LOBE_COLORS[reg], lw=2.5, label=f"Ex: {ex['pair']}")
            ax.plot(freqs, ex["aperiodic"], color="#0F172A", ls="--", lw=1.5, label="1/f fit")
            ax.set_xscale("log"); ax.set_xlim(1.0, 45.0); ax.set_ylim(y_lo, y_hi)
            ax.set_xticks(ticks); ax.get_xaxis().set_major_formatter(ScalarFormatter()); ax.minorticks_off()
            ax.grid(axis="y", alpha=0.22, lw=0.7)
            ax.set_title(f"{reg} (n={len(g)})", fontsize=13.0, fontweight="bold", color=LOBE_COLORS[reg])
            if ax_idx >= 4:
                ax.set_xlabel("Frequency (Hz, log scale)", fontsize=10.5, fontweight="bold")
            if ax_idx % 4 == 0:
                ax.set_ylabel(ylab, fontsize=10.5, fontweight="bold")
            ax.legend(loc="upper right", fontsize=8.2, frameon=True)

        ax_ov = axes_flat[7]
        ax_ov.axhline(0, color="0.2", lw=1.0, ls=":")
        for reg in REGION_ORDER:
            if reg in exemplar_flats:
                f_r, fl_r, p_r = exemplar_flats[reg]
                ax_ov.plot(f_r, fl_r, color=LOBE_COLORS[reg], lw=3.0 if reg == "CM" else 1.8, label=f"{reg} ({p_r})")
        ax_ov.set_xscale("log"); ax_ov.set_xlim(1.0, 45.0)
        ax_ov.set_xticks(ticks); ax_ov.get_xaxis().set_major_formatter(ScalarFormatter()); ax_ov.minorticks_off()
        ax_ov.set_title("1/f-Removed Periodic Overlay", fontsize=13.0, fontweight="bold")
        ax_ov.set_xlabel("Frequency (Hz, log scale)", fontsize=10.5, fontweight="bold")
        ax_ov.set_ylabel("Aperiodic-Adjusted log10 Power", fontsize=10.5, fontweight="bold")
        ax_ov.legend(loc="upper right", fontsize=7.8, ncols=2, frameon=True)

        fig.suptitle(f"Single-Subject Sanity Check ({pat}, Awake)", fontsize=17.0, fontweight="bold", y=0.985)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        sns.despine(fig)
        _savefig(fig, cfg, f"aim1_exemplar_psd_{pat}", dpi=250)


def fig_aim1_metrics(cfg: Config, met: pd.DataFrame) -> None:
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in met.columns]
    regions = [r for r in REGION_ORDER if r in set(met["region"])]
    pal = _palette(regions)
    pm = met.groupby(["patient", "region"])[metrics].mean().reset_index()
    n = len(metrics)
    fig, axes = plt.subplots(int(np.ceil(n / 2)), 2, figsize=(14.5, 3.1 * np.ceil(n / 2)), squeeze=False)
    for ax, m in zip(axes.flat, metrics):
        sns.boxplot(data=met, x="region", y=m, order=regions, palette=pal, ax=ax, fliersize=0,
                    linewidth=0.8, boxprops=dict(alpha=0.35), hue="region", legend=False)
        sns.stripplot(data=pm, x="region", y=m, order=regions, color="k", size=4, ax=ax, jitter=0.15)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=45, labelsize=9.5)
        ax.set_title(metric_label(m), fontsize=12.5, fontweight="bold")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Awake: Oscillation & High-Frequency Metrics by Region", fontsize=14.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975]); sns.despine(fig)
    _savefig(fig, cfg, "aim1_metrics_by_region")


def fig_aim1_percentile(cfg: Config) -> None:
    p = cfg.deriv("stats", "aim1_cm_percentile_pairs.csv", mkdir=False)
    if not p.exists():
        return
    pct = pd.read_csv(p)
    order = [metric_label(m) for m in pd.unique(pct["metric"])]
    pct = pct.assign(metric_label=pct["metric"].map(metric_label))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.stripplot(data=pct, x="metric_label", y="percentile", order=order, hue="patient", dodge=False, size=7, ax=ax, jitter=0.2)
    ax.axhline(50, color="k", ls="--", lw=0.9)
    ax.set_ylim(0, 100); ax.set_ylabel("CM percentile within patient", fontsize=12); ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=10.5)
    ax.set_title("Within-Patient CM Rank Across Contacts (<50 = Quieter Than Typical)", fontsize=13.0, fontweight="bold")
    ax.legend(fontsize=8.2, ncols=2, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    fig.tight_layout(); sns.despine(fig)
    _savefig(fig, cfg, "aim1_cm_percentile")


def fig_aim1_specificity(cfg: Config, met: pd.DataFrame) -> None:
    d = _aim1_region_classes(met)
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in d.columns]
    if not metrics:
        return
    pm = d.groupby(["patient", "cls"])[metrics].mean()
    n_pats = pm.index.get_level_values(0).nunique()
    ncols = 4
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.6 * nrows), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        if idx >= len(metrics):
            ax.axis("off"); continue
        m = metrics[idx]
        _plot_specificity_panel(ax, pm[m].unstack(), REGION_ORDER, show_xticks=True)
        ax.set_title(metric_label(m, wrap=True), fontsize=13.0, fontweight="bold", pad=8)
    fig.suptitle(f"Aim 1 Awake: CM vs. Cortical Macro-Regions (N={n_pats})", fontsize=17.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.6, w_pad=1.3); sns.despine(fig)
    _savefig(fig, cfg, "aim1_specificity", dpi=300)


def _fmt_p(val) -> str:
    if pd.isna(val):
        return "n/a"
    if val < 1e-15:
        return "< 1e-15"
    return f"{val:.1e}" if val < 0.001 else (f"{val:.3f}" if val < 0.01 else f"{val:.2f}")


def _add_effect_guides(ax, show_legend: bool = True, symmetric: bool = False, legend_fs: float = 10.0) -> None:
    ax.axvline(0, color="k", lw=1.2, zorder=1)
    ax.axvline(-0.8, color="#d62728", ls=":", lw=1.2, zorder=1, label="Large (|dz|=0.8)")
    ax.axvline(-0.5, color="#b8860b", ls=":", lw=1.2, zorder=1, label="Medium (|dz|=0.5)")
    if symmetric:
        ax.axvline(0.8, color="#d62728", ls=":", lw=1.2, zorder=1)
        ax.axvline(0.5, color="#b8860b", ls=":", lw=1.2, zorder=1)
    ax.grid(True, alpha=0.35)
    if show_legend:
        ax.legend(loc="upper left", fontsize=legend_fs, frameon=True)


def _bar_colors(df: pd.DataFrame) -> list[str]:
    return [
        "#d62728" if (r["p_wilcoxon_fdr"] < 0.05 and r["cohen_dz"] < 0)
        else ("#1f77b4" if r["p_wilcoxon_fdr"] < 0.05 else "0.65")
        for _, r in df.iterrows()
    ]


def _annotate_bars(ax, df: pd.DataFrame, beta_col: str, p_lmm_col: str, se_col: str | None = None,
                   pad: float = 0.05, fs: float = 10.0, compact: bool = False) -> None:
    for i, r in df.iterrows():
        dz, pw = r["cohen_dz"], _fmt_p(r["p_wilcoxon_fdr"])
        if pd.isna(r.get(beta_col, np.nan)):
            txt = f"$d_z={dz:+.2f}$ ({pw})"
        elif compact:
            txt = f"$d_z={dz:+.2f}$ ({pw})\n$\\beta={r[beta_col]:+.2f}$ ({_fmt_p(r[p_lmm_col])})"
        elif se_col and pd.notna(r.get(se_col, np.nan)):
            txt = f"$d_z={dz:+.2f}$ ($p_{{adj}}={pw}$)\n$\\beta={r[beta_col]:+.2f} \\pm {r[se_col]:.2f}$ ($p_{{adj}}={_fmt_p(r[p_lmm_col])}$)"
        else:
            txt = f"$d_z={dz:+.2f}$ ($p_{{adj}}={pw}$)\n$\\beta={r[beta_col]:+.2f}$ ($p_{{adj}}={_fmt_p(r[p_lmm_col])}$)"
        ax.text(dz - pad if dz < 0 else dz + pad, i, txt, va="center", ha="right" if dz < 0 else "left", fontsize=fs)


def fig_aim1_effect_sizes(cfg: Config) -> None:
    p_rest = cfg.deriv("stats", "aim1_cm_vs_rest.csv", mkdir=False)
    p_spec = cfg.deriv("stats", "aim1_specificity.csv", mkdir=False)
    if not p_rest.exists():
        return
    rest = pd.read_csv(p_rest).sort_values("cohen_dz", ascending=True).reset_index(drop=True)

    # Standalone CM vs All Cortex panel
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    ax.barh([metric_label(m) for m in rest["metric"]], rest["cohen_dz"], color=_bar_colors(rest), alpha=0.88, height=0.62)
    _add_effect_guides(ax)
    _annotate_bars(ax, rest, "beta_cm", "p_lmm_fdr", se_col="se", fs=10.5)
    ax.set_xlim(min(-3.65, rest["cohen_dz"].min() - 2.45), max(2.95, rest["cohen_dz"].max() + 1.45))
    ax.set_xlabel("Paired Effect Size ($d_z$)", fontsize=12.0)
    ax.set_title("Aim 1: CM vs. All Cortical Regions (Negative = CM Quieter)", fontweight="bold", fontsize=14.5)
    fig.tight_layout(); sns.despine(fig)
    _savefig(fig, cfg, "aim1_cm_vs_rest_effect_sizes")

    if not p_spec.exists():
        return
    spec = pd.read_csv(p_spec)
    metric_titles = [(m, metric_label(m)) for m in cfg["stats"]["primary_metrics"] if m in set(spec["metric"])]
    if not metric_titles:
        return
    contrast_order = spec[spec["metric"] == metric_titles[0][0]].sort_values("cohen_dz", ascending=True)["contrast"].tolist()
    n_tot = len(metric_titles)
    nrows, ncols = (3, 3) if n_tot > 7 else (2, 4)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18.5 if nrows == 3 else 22.0, 4.6 * nrows), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    xlim = (min(-4.55, spec["cohen_dz"].min() - 2.6), max(3.15, spec["cohen_dz"].max() + 2.1))
    for idx, (m, title) in enumerate(metric_titles):
        ax = axes_flat[idx]
        sub = spec[spec["metric"] == m].set_index("contrast").reindex(contrast_order).dropna(subset=["cohen_dz"]).reset_index()
        ax.barh(sub["contrast"], sub["cohen_dz"], color=_bar_colors(sub), alpha=0.88, height=0.64)
        _add_effect_guides(ax, show_legend=False, symmetric=True)
        _annotate_bars(ax, sub, "beta_lmm", "p_lmm_fdr", pad=0.06, fs=10.0, compact=True)
        ax.set_xlim(*xlim)
        ax.set_title(f"{chr(65 + idx)}. {title}", fontweight="bold", fontsize=13.0)
    for ax_unused in axes_flat[n_tot:]:
        ax_unused.axis("off")
    fig.suptitle(f"Aim 1 Cortical Lobe Contrasts Across All {n_tot} Primary Metrics", fontweight="bold", fontsize=16.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); sns.despine(fig)
    _savefig(fig, cfg, "aim1_specificity_effect_sizes")


# ============================================================================= Aim 2
def _deconflict_y(ys: np.ndarray, lo: float, hi: float, min_sep: float) -> np.ndarray:
    out = ys.astype(float).copy()
    if len(out) <= 1:
        return np.clip(out, lo, hi)
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + min_sep)
    if out[-1] > hi:
        out[-1] = hi
        for k in range(len(out) - 2, -1, -1):
            out[k] = min(out[k], out[k + 1] - min_sep)
    return out


def _plot_trajectory_panel(ax, traj: pd.DataFrame, states: list[str], color: str, headroom: float) -> None:
    end_pts = []
    for pat, row in traj.iterrows():
        vals = row.values.astype(float)
        idx = np.where(np.isfinite(vals))[0]
        if len(idx):
            ax.plot(idx, vals[idx], color=color, alpha=0.45, lw=1.4, marker="o", ms=4.8)
            end_pts.append((float(vals[idx[-1]]), int(idx[-1]), pat.replace("SK-", "")))
    ax.plot(range(len(states)), traj.mean(axis=0).values, color="k", lw=3.0, marker="s", ms=6.8, zorder=5)
    valid_vals = traj.values[np.isfinite(traj.values)]
    if not len(valid_vals):
        return
    ax.margins(y=0.22)
    y_lo, y_hi = ax.get_ylim()
    span = max(y_hi - y_lo, 1e-6)
    ax.set_ylim(y_lo, y_hi + headroom * span)
    for x_pos in sorted({pt[1] for pt in end_pts}):
        grp = sorted([pt for pt in end_pts if pt[1] == x_pos], key=lambda t: t[0])
        ys_adj = _deconflict_y(np.array([pt[0] for pt in grp]), y_lo + 0.04 * span, y_hi + 0.01 * span, 0.095 * span)
        for (_, _, lbl), y_adj in zip(grp, ys_adj):
            ax.text(x_pos + 0.055, y_adj, lbl, va="center", ha="left", fontsize=9.8, color="0.25")


def _style_aim2_ax(ax, states: list[str], metric: str, sub_txt: str, is_sig: bool, xlim, title_fs: float = 9.2) -> None:
    short = {"Pre-Emergence": "Pre-\nEmergence", "Post-Emergence": "Post-\nEmergence", "Awake": "Awake\n(EMU)"}
    ax.set_xticks(range(len(states)), [short.get(s, s) for s in states], fontsize=8.6)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", alpha=0.22, lw=0.7)
    mlab = metric_label(metric, wrap=True)
    ax.set_title(f"{mlab}\n{sub_txt}" if sub_txt else mlab, fontsize=title_fs, pad=8,
                 color="#b22222" if is_sig else "#0F172A", fontweight="bold" if is_sig else "normal")


def fig_aim2_all(cfg: Config, met: pd.DataFrame) -> None:
    from .stats import CORTICAL_ORDER, STATE_ORDER

    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in met.columns]
    if met.empty or not metrics:
        return
    states = [s for s in STATE_ORDER if s in set(met["state"])]
    pm = met.groupby(["patient", "state", "region2"])[metrics].mean()
    comps = [c for c in CORTICAL_ORDER if c in set(met["region2"]) and met.loc[met["region2"] == c, "state"].nunique() >= 2]

    # 1. CM minus comparator trajectories + all 3 LMM interactions
    p_lmm = cfg.deriv("stats", "aim2_lmm.csv", mkdir=False)
    lmm_inter = {}
    if p_lmm.exists():
        for _, r in pd.read_csv(p_lmm).query("term.str.contains(':', na=False)", engine="python").iterrows():
            ts = str(r["term"])
            tag = "PostAwk" if "Treatment('Post-Emergence'))[T.Awake]" in ts else ("PrePost" if "Post-Emergence" in ts else "PreAwk")
            lmm_inter[(r["comparator"], r["metric"], tag)] = (float(r["beta"]), float(r["p"]))

    if comps:
        fig, axes = plt.subplots(len(comps), len(metrics), figsize=(max(22.0, 3.6 * len(metrics)), 5.3 * len(comps)), squeeze=False)
        for i, comp in enumerate(comps):
            for j, m in enumerate(metrics):
                ax = axes[i, j]
                w = pm[m].unstack("region2")
                if "CM" not in w or comp not in w:
                    ax.axis("off"); continue
                diff = (w["CM"] - w[comp]).unstack("state").reindex(columns=states)
                ax.axhline(0, color="0.3", ls=":", lw=1.0)
                _plot_trajectory_panel(ax, diff, states, LOBE_COLORS.get(comp, "#1f77b4"), headroom=0.22)
                for k, st in enumerate(states):
                    vals = diff[st].dropna()
                    if len(vals) > 1 and vals.std(ddof=1) > 0:
                        ax.text(k, 0.96, f"$d_z={vals.mean() / vals.std(ddof=1):+.2f}$", transform=ax.get_xaxis_transform(),
                                ha="center", va="top", fontsize=9.2, fontweight="bold",
                                bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))
                is_sig, lines = False, []
                for row_tags in [[("PrePost", "Pre→Post"), ("PostAwk", "Post→Awk")], [("PreAwk", "Pre→Awk")]]:
                    parts = []
                    for tag, lbl in row_tags:
                        if (comp, m, tag) in lmm_inter:
                            pv = lmm_inter[(comp, m, tag)][1]
                            is_sig = is_sig or (pv < 0.05)
                            parts.append(f"{lbl} p={_fmt_p(pv)}{'*' if pv < 0.05 else ''}")
                    if parts:
                        lines.append(" | ".join(parts))
                _style_aim2_ax(ax, states, m, "\n".join(lines), is_sig, xlim=(-0.42, len(states) - 0.42))
                if j == 0:
                    ax.set_ylabel(f"CM − {comp}", fontsize=14.5, fontweight="bold")
        fig.suptitle("Aim 2: CM − Cortical Lobes Across Pre-Emergence → Post-Emergence → Awake", y=0.985, fontsize=17.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.92]); sns.despine(fig)
        _savefig(fig, cfg, "aim2_cm_minus_comparator", dpi=300)

    # 2. Individual regional trajectories (CM, Frontal, Temporal)
    regions = ["CM"] + comps
    fig, axes = plt.subplots(len(regions), len(metrics), figsize=(max(22.0, 3.6 * len(metrics)), 4.9 * len(regions)), squeeze=False)
    trans_specs = [
        ("Pre-Emergence", "Post-Emergence", "Pre→Post", 0.5, 0.96),
        ("Post-Emergence", "Awake", "Post→Awk", 1.5, 0.96),
        ("Pre-Emergence", "Awake", "Pre→Awk", 1.0, 0.84),
    ]
    for i, reg in enumerate(regions):
        for j, m in enumerate(metrics):
            ax = axes[i, j]
            w = pm[m].unstack("region2")
            if reg not in w:
                ax.axis("off"); continue
            traj = w[reg].unstack("state").reindex(columns=states)
            _plot_trajectory_panel(ax, traj, states, LOBE_COLORS.get(reg, "0.4"), headroom=0.30)
            sub_parts, is_sig = [], False
            dfmt = "+.3f" if m == "rms_hp100" else "+.2f"
            for s0, s1, tag, bx, by in trans_specs:
                if s0 in traj.columns and s1 in traj.columns:
                    deltas = (traj[s1] - traj[s0]).dropna()
                    if len(deltas) > 1:
                        dz = float(deltas.mean() / deltas.std(ddof=1)) if deltas.std(ddof=1) > 0 else 0.0
                        pv = float(ss.ttest_1samp(deltas, 0.0).pvalue)
                        is_sig = is_sig or (pv < 0.05)
                        sub_parts.append(f"{tag}: Δ={deltas.mean():{dfmt}} (p={_fmt_p(pv)}{'*' if pv < 0.05 else ''})")
                        badge = f"Pre→Awk $d_z={dz:+.2f}$" if tag == "Pre→Awk" else f"$d_z={dz:+.2f}$"
                        ax.text(bx, by, badge, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.6,
                                fontweight="bold", bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))
            _style_aim2_ax(ax, states, m, "\n".join(sub_parts), is_sig, xlim=(-0.28, len(states) - 0.42), title_fs=9.0)
            if j == 0:
                ax.set_ylabel(reg, fontsize=14.5, fontweight="bold")
    fig.suptitle("Aim 2: Individual Regional Trajectories Across Pre-Emergence → Post-Emergence → Awake", y=0.988, fontsize=18.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); sns.despine(fig)
    _savefig(fig, cfg, "aim2_regional_trajectories", dpi=300)

    # 3. All-states specificity ladder
    fig, axes = plt.subplots(len(states), len(metrics), figsize=(max(24.0, 3.3 * len(metrics)), 3.8 * len(states)), squeeze=False)
    for i, st in enumerate(states):
        for j, m in enumerate(metrics):
            ax = axes[i, j]
            if st not in pm.index.get_level_values("state"):
                ax.axis("off"); continue
            w = pm.xs(st, level="state")[m].unstack("region2")
            _plot_specificity_panel(ax, w, REGION_ORDER, show_xticks=(i == len(states) - 1))
            if i == 0:
                ax.set_title(metric_label(m, wrap=True), fontsize=13.0, fontweight="bold", pad=8)
            if j == 0:
                n_p = int(w["CM"].dropna().shape[0]) if "CM" in w else 0
                ax.set_ylabel(f"{st}\n(n={n_p})", fontsize=12.5, fontweight="bold")
    fig.suptitle("Aim 2: CM vs. Cortical Macro-Regions Across States", fontsize=17.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); sns.despine(fig)
    _savefig(fig, cfg, "aim2_specificity_all_states", dpi=300)

    # 4. Flattened periodic spectra across states
    models = _load_models(cfg, met)
    if not models.empty:
        curves = _patient_mean_curves(models, "flat", ["region", "state"])
        fig, axes = plt.subplots(1, len(states), figsize=(5.8 * len(states), 4.8), sharey=True, squeeze=False)
        for ax, st in zip(axes[0], states):
            for reg in REGION_ORDER:
                if (reg, st) in curves:
                    f, m, s, k = curves[(reg, st)]
                    ax.plot(f, m, color=LOBE_COLORS[reg], lw=3.0 if reg == "CM" else 2.1, label=f"{reg} (n={k})")
                    ax.fill_between(f, m - s, m + s, color=LOBE_COLORS[reg], alpha=0.18 if reg == "CM" else 0.09, lw=0)
            ax.axhline(0, color="k", lw=0.7, ls=":"); ax.set_title(st, fontsize=14.0, fontweight="bold")
            ax.set_xlabel("Frequency (Hz)", fontsize=12.0, fontweight="bold"); ax.legend(fontsize=9.0, loc="upper right")
        axes[0, 0].set_ylabel("Aperiodic-Adjusted log10 Power", fontsize=12.0, fontweight="bold")
        fig.suptitle("Aim 2 Periodic Spectra Across States", fontsize=16.0, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.93]); sns.despine(fig)
        _savefig(fig, cfg, "aim2_flattened_spectra", dpi=300)


# ============================================================================= Aim 3
def fig_aim3_all(cfg: Config) -> None:
    from .stats import SLEEP_STAGES, STATES_7, align_aim2_for_sleep, load_sleep_metrics

    df_sleep = load_sleep_metrics(cfg)
    if df_sleep.empty:
        return
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in df_sleep.columns]
    pm = df_sleep.groupby(["patient", "stage", "cls"])[metrics].mean().reset_index()
    cm_keys = set(zip(pm.loc[pm["cls"] == "CM", "patient"], pm.loc[pm["cls"] == "CM", "stage"]))
    pm = pm[[(p, s) in cm_keys for p, s in zip(pm["patient"], pm["stage"])]].copy()
    pm_anes = align_aim2_for_sleep(cfg, df_sleep, metrics)
    nlabel = norm_label(get_norm_mode(cfg))

    sleep_stages = [st for st in SLEEP_STAGES if (pm["stage"] == st).any()]
    has_anes = not pm_anes.empty
    all_rows = sleep_stages + ([st for st in ("PACU", "ANES") if (pm_anes["stage"] == st).any()] if has_anes else [])
    pm_comb = pd.concat([pm, pm_anes], ignore_index=True) if has_anes else pm
    stage_ylabel = {"PACU": "Post-Emerg.\n(PACU)", "ANES": "Pre-Emerg.\n(ANES)"}

    # 1. Combined sleep (+ PACU/ANES) all-metrics ladder
    fig, axes = plt.subplots(len(all_rows), len(metrics), figsize=(max(24.0, 3.35 * len(metrics)), 3.05 * len(all_rows)), sharex=True, squeeze=False)
    for row_idx, st in enumerate(all_rows):
        st_df = pm_comb[pm_comb["stage"] == st]
        n_p = st_df["patient"].nunique()
        is_anes = st in ("PACU", "ANES")
        for col_idx, m in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            w = st_df.pivot_table(index="patient", columns="cls", values=m)
            _plot_specificity_panel(
                ax, w, REGION_ORDER, show_xticks=(row_idx == len(all_rows) - 1),
                badge_cm_vs_ctx=True, badge_fs=8.8, show_n_if_lt=n_p if is_anes else None,
            )
            if is_anes:
                ax.set_facecolor("#F8FAFF")
            if row_idx == 0:
                ax.set_title(metric_label(m, wrap=True), fontsize=13.5, fontweight="bold", pad=10)
            if col_idx == 0:
                ax.set_ylabel(f"{stage_ylabel.get(st, st)}\n(n={n_p})", fontsize=12.5, fontweight="bold",
                              color="#1D4ED8" if is_anes else "#0F172A")
    fig.suptitle(
        f"Aim 3: CM vs. Cortical Macro-Regions Across Sleep & Wake (N={pm['patient'].nunique()}, {nlabel})",
        y=0.988, fontsize=17.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95]); sns.despine(fig)
    _savefig(fig, cfg, "aim3_specificity_aim1metrics_all_stages", dpi=300)

    # 2. Per-stage 2x4 slides
    ncols = 4
    nrows = int(np.ceil(len(metrics) / ncols))
    for st in sleep_stages:
        st_df = pm[pm["stage"] == st]
        fig_s, axes_s = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.8 * nrows), squeeze=False)
        for idx, ax in enumerate(axes_s.flat):
            if idx >= len(metrics):
                ax.axis("off"); continue
            m = metrics[idx]
            _plot_specificity_panel(ax, st_df.pivot_table(index="patient", columns="cls", values=m), REGION_ORDER,
                                    show_xticks=True, badge_cm_vs_ctx=True)
            ax.set_title(metric_label(m, wrap=True), fontsize=13.0, fontweight="bold", pad=9)
        fig_s.suptitle(f"Aim 3 — Sleep {st}: CM vs. Cortical Macro-Regions (N={st_df['patient'].nunique()}, {nlabel})",
                       y=0.985, fontsize=17.0, fontweight="bold")
        fig_s.tight_layout(rect=[0, 0, 1, 0.94]); sns.despine(fig_s)
        _savefig(fig_s, cfg, f"aim3_specificity_aim1metrics_sleep_{st}", dpi=300)

    # 3. Matched within-subject 7-state comparison (Sleep vs. Anesthesia)
    if not has_anes:
        return
    matched = sorted(set(pm["patient"]) & set(pm_anes["patient"]))
    if len(matched) < 3:
        return
    stats7_path = cfg.deriv("sleep", "sleep_vs_anesthesia_stats.csv", mkdir=False)
    stats7 = pd.read_csv(stats7_path) if stats7_path.exists() else pd.DataFrame()
    pm_m = pd.concat([pm[pm["patient"].isin(matched)], pm_anes[pm_anes["patient"].isin(matched)]], ignore_index=True)
    pat_lobes = {
        p: sorted(set(pm_anes.loc[(pm_anes["patient"] == p) & pm_anes["cls"].isin(["Frontal", "Temporal"]), "cls"])) or ["Frontal", "Temporal"]
        for p in matched
    }
    xlabels_7 = ["WAKE", "N1", "N2", "N3", "REM", "PACU\n(Post)", "ANES\n(Pre)"]
    state_colors = {"WAKE": "#EA580C", "N1": "#16A34A", "N2": "#0284C7", "N3": "#1D4ED8", "REM": "#9333EA", "PACU": "#E11D48", "ANES": "#7F1D1D"}
    cmap_pat = plt.get_cmap("tab10")
    pat_colors = {p: cmap_pat(i % 10) for i, p in enumerate(matched)}

    for view_name, draw_zero, out_stem, title_mid in [
        ("CM", False, "aim3_sleep_vs_anesthesia_cm", "CM Thalamus Across Natural Sleep/Wake & Propofol Anesthesia"),
        ("CM_minus_Cortex", True, "aim3_sleep_vs_anesthesia_cm_minus_cortex", "CM − Matched Cortex Across All 7 Consciousness States"),
    ]:
        fig, axes = plt.subplots(2, 4, figsize=(19.2, 10.6), squeeze=False)
        xs = np.arange(len(STATES_7))
        for idx, ax in enumerate(axes.flat):
            if idx >= len(metrics):
                ax.axis("off"); continue
            m = metrics[idx]
            mat = pd.DataFrame(index=matched, columns=STATES_7, dtype=float)
            for p in matched:
                for st in STATES_7:
                    sub = pm_m[(pm_m["patient"] == p) & (pm_m["stage"] == st)]
                    cm_v = sub.loc[sub["cls"] == "CM", m].dropna()
                    ctx_v = sub.loc[sub["cls"].isin(pat_lobes[p]), m].dropna()
                    if len(cm_v):
                        mat.loc[p, st] = float(cm_v.mean()) if view_name == "CM" else (
                            float(cm_v.mean()) - float(ctx_v.mean()) if len(ctx_v) else np.nan
                        )
            if draw_zero:
                ax.axhline(0.0, color="0.35", ls=":", lw=1.0)
            ax.axvline(4.5, color="#94A3B8", ls="--", lw=1.1)
            ax.axvspan(4.5, len(STATES_7) - 0.5, color="#FEF2F2", alpha=0.38, zorder=0)
            for p in matched:
                vals = mat.loc[p].values.astype(float)
                ok = np.where(np.isfinite(vals))[0]
                if len(ok):
                    ax.plot(xs[ok], vals[ok], color=pat_colors[p], lw=1.35, alpha=0.55, marker="o", ms=4.0, label=p if idx == 0 else None)
            means, sems = mat.mean(axis=0).values.astype(float), mat.sem(axis=0).values.astype(float)
            ok_m = np.where(np.isfinite(means))[0]
            if len(ok_m):
                ax.plot(xs[ok_m], means[ok_m], color="#0F172A", lw=2.8, zorder=5)
                ax.errorbar(xs[ok_m], means[ok_m], yerr=sems[ok_m], fmt="none", ecolor="#0F172A", capsize=3.0, zorder=5)
                for k in ok_m:
                    ax.scatter([xs[k]], [means[k]], color=state_colors[STATES_7[k]], s=72, zorder=6, edgecolors="white", linewidths=0.8)
            ax.set_xlim(-0.45, len(STATES_7) - 0.55); ax.margins(y=0.18)
            y_lo, y_hi = ax.get_ylim()
            ax.set_ylim(y_lo, y_hi + 0.32 * max(y_hi - y_lo, 1e-6))
            ax.set_xticks(xs, xlabels_7, fontsize=9.0); ax.grid(axis="y", alpha=0.22, lw=0.7)
            if not stats7.empty:
                sub_s = stats7[(stats7["view"] == view_name) & (stats7["metric"] == m)]
                lines, any_sig = [], False
                for s0, s1, lbl in [("WAKE", "ANES", "ANES vs WAKE"), ("N3", "ANES", "ANES vs N3"), ("WAKE", "PACU", "PACU vs WAKE")]:
                    hit = sub_s[(sub_s["state_a"] == s0) & (sub_s["state_b"] == s1)]
                    if len(hit):
                        r = hit.iloc[0]
                        sig = float(r["p_ttest"]) < 0.05
                        any_sig = any_sig or sig
                        lines.append(f"{lbl}: $d_z$={r['cohen_dz']:+.2f} (p={_fmt_p(r['p_ttest'])}{'*' if sig else ''})")
                if lines:
                    ax.text(0.5, 0.975, "\n".join(lines), transform=ax.transAxes, ha="center", va="top", fontsize=8.0,
                            color="#991B1B" if any_sig else "#1E293B", fontweight="bold" if any_sig else "normal",
                            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2" if any_sig else "#F8FAFC",
                                      ec="#DC2626" if any_sig else "#CBD5E1", alpha=0.95))
            ax.set_title(metric_label(m, wrap=True), fontsize=12.5, fontweight="bold", pad=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.928), ncol=min(len(matched), 8), frameon=True)
        fig.suptitle(f"Aim 3 vs. Aim 2 (Matched N={len(matched)}, {nlabel}): {title_mid}", y=0.985, fontsize=16.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.895]); sns.despine(fig)
        _savefig(fig, cfg, out_stem, dpi=300)


# ============================================================================= QC
def fig_qc(cfg: Config) -> None:
    p_loc = cfg.deriv("localization", "pairs.csv", mkdir=False)
    if p_loc.exists():
        pairs = pd.read_csv(p_loc).dropna(subset=["x", "y", "z"])
        if not pairs.empty:
            try:
                from nilearn import plotting
                regions = [r for r in REGION_ORDER + ["WM"] if r in set(pairs["region"])]
                pal = _palette(regions); pal["WM"] = (0.8, 0.8, 0.8)
                fig = plt.figure(figsize=(12, 4.5))
                disp = plotting.plot_glass_brain(None, display_mode="lzr", figure=fig, title="Bipolar pairs by region (MNI)")
                for r in regions:
                    g = pairs[pairs["region"] == r]
                    disp.add_markers(g[["x", "y", "z"]].values, marker_color=[pal[r]], marker_size=40 if r == "CM" else 6)
                _savefig(fig, cfg, "qc_localization_glassbrain")
            except ImportError:
                log.info("nilearn not installed; skipping qc_localization_glassbrain")

            cm = pairs[pairs["region"] == "CM"]
            if len(cm):
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                for ax, (a, b) in zip(axes, [("x", "y"), ("x", "z"), ("y", "z")]):
                    for pat, g in cm.groupby("patient"):
                        ax.scatter(g[a], g[b], s=40, label=pat)
                    ax.set_xlabel(f"MNI {a}"); ax.set_ylabel(f"MNI {b}")
                axes[-1].legend(fontsize=7, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
                fig.suptitle("CM bipolar-pair midpoints (MNI mm)"); fig.tight_layout(); sns.despine(fig)
                _savefig(fig, cfg, "qc_cm_coordinates")

    p_met = cfg.deriv("specparam", "metrics.csv", mkdir=False)
    if p_met.exists():
        met = pd.read_csv(p_met)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        sns.histplot(data=met, x="r2", hue="dataset", bins=40, ax=axes[0], element="step")
        axes[0].axvline(cfg["spectral"]["min_r2"], color="k", ls="--")
        sns.histplot(data=met, x="n_epochs", hue="dataset", bins=40, ax=axes[1], element="step")
        axes[1].axvline(cfg["spectral"]["min_epochs"], color="k", ls="--")
        q = met.groupby(["dataset", "region"])["qc_ok"].mean().reset_index()
        sns.barplot(data=q, x="region", y="qc_ok", hue="dataset", ax=axes[2])
        axes[2].tick_params(axis="x", rotation=60, labelsize=7); axes[2].set_ylabel("fraction passing QC")
        fig.tight_layout(); sns.despine(fig)
        _savefig(fig, cfg, "qc_fit_quality")


def make_all(cfg: Config, aims: tuple[int, ...] = (1, 2, 3)) -> None:
    from .stats import aim1_metrics, aim2_data

    if 1 in aims or 2 in aims:
        fig_qc(cfg)
    if 1 in aims:
        a1 = aim1_metrics(cfg)
        if len(a1):
            fig_aim1_spectra(cfg, a1)
            fig_aim1_exemplar_psds(cfg, a1)
            fig_aim1_metrics(cfg, a1)
            fig_aim1_percentile(cfg)
            fig_aim1_specificity(cfg, a1)
            fig_aim1_effect_sizes(cfg)
    if 2 in aims:
        a2 = aim2_data(cfg)
        if len(a2):
            fig_aim2_all(cfg, a2)
    if 3 in aims:
        fig_aim3_all(cfg)

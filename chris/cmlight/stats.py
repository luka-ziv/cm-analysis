"""Unified statistics for Aim 1 (awake), Aim 2 (anesthesia -> emergence -> awake), and Aim 3 (overnight sleep).

Contacts are nested in patients, so comparisons either fit random-intercept linear mixed models
(`metric ~ predictor + (1 | patient)`) or aggregate to patient means prior to paired Wilcoxon / t-tests.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats as ss

from .config import Config, get_norm_mode

log = logging.getLogger(__name__)

CORTICAL_ORDER = ["Frontal", "Parietal", "Temporal", "Occipital", "Insula", "Cingulate"]
CORTEX = set(CORTICAL_ORDER)
REGION_ORDER = ["CM"] + CORTICAL_ORDER
STATE_ORDER = ["Pre-Emergence", "Post-Emergence", "Awake"]
SLEEP_STAGES = ("WAKE", "N1", "N2", "N3", "REM")
STATES_7 = ["WAKE", "N1", "N2", "N3", "REM", "PACU", "ANES"]


# ----------------------------------------------------------------------------- shared helpers
def _is_true_series(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))


def _fdr(p) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def _mixedlm(formula: str, df: pd.DataFrame):
    import statsmodels.formula.api as smf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        last_err = None
        for reml in (True, False):
            for meth in (["lbfgs", "powell"], ["powell", "nm"]):
                try:
                    fit = smf.mixedlm(formula, df, groups=df["patient"]).fit(reml=reml, method=meth)
                    if np.all(np.isfinite(fit.params.values)):
                        return fit
                except Exception as e:  # noqa: BLE001
                    last_err = e
        log.warning("mixedlm failed (%s): %s", formula, last_err)
        return None


def _wilcoxon(x, y=None) -> tuple[float, float, int]:
    d = np.asarray(x, float) - (0.0 if y is None else np.asarray(y, float))
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.allclose(d, 0):
        return np.nan, np.nan, len(d)
    r = ss.wilcoxon(d)
    return float(r.statistic), float(r.pvalue), len(d)


def _dz(x, y) -> float:
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.isfinite(d)]
    return float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 0 else np.nan


def _gee_logit(d: pd.DataFrame, col: str) -> dict:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    out = dict(prop_cm=d.loc[d["is_cm"] == 1, col].mean(), prop_other=d.loc[d["is_cm"] == 0, col].mean())
    if any(p in (0.0, 1.0) or pd.isna(p) for p in (out["prop_cm"], out["prop_other"])):
        out.update(log_odds_cm=np.nan, p=np.nan, error="perfect separation / constant group")
        return out
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.gee(
                f"{col} ~ is_cm", "patient", d,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            ).fit()
        out.update(log_odds_cm=float(fit.params["is_cm"]), p=float(fit.pvalues["is_cm"]))
    except Exception as e:  # noqa: BLE001
        out.update(log_odds_cm=np.nan, p=np.nan, error=str(e)[:80])
    return out


def _paired_contrast(met: pd.DataFrame, m: str, grp1: set[str], grp0: set[str], col: str = "region") -> dict:
    """Within-patient contrast of grp1 vs grp0: LMM (pairs nested in patients) + patient-level Wilcoxon."""
    d = met[met[col].isin(grp1 | grp0)][["patient", col, m]].dropna().copy()
    d["is1"] = d[col].isin(grp1).astype(int)
    both = d.groupby("patient")["is1"].nunique()
    d = d[d["patient"].isin(both[both == 2].index)]
    if d.empty:
        return dict(n_patients=0)
    pm = d.groupby(["patient", "is1"])[m].mean().unstack().reindex(columns=[0, 1]).dropna()
    if len(pm) < 3:
        return dict(n_patients=len(pm))
    fit = _mixedlm(f"{m} ~ is1", d)
    w, p, n = _wilcoxon(pm[1], pm[0])
    return dict(
        n_patients=n,
        mean_1=float(pm[1].mean()),
        mean_0=float(pm[0].mean()),
        diff=float((pm[1] - pm[0]).mean()),
        n_1_lower=int((pm[1] < pm[0]).sum()),
        cohen_dz=_dz(pm[1], pm[0]),
        wilcoxon_W=w,
        p_wilcoxon=p,
        beta_lmm=float(fit.params.get("is1", np.nan)) if fit else np.nan,
        p_lmm=float(fit.pvalues.get("is1", np.nan)) if fit else np.nan,
    )


# ----------------------------------------------------------------------------- data loaders
def load_metrics(cfg: Config, dataset: str) -> pd.DataFrame:
    path = cfg.deriv("specparam", "metrics.csv", mkdir=False)
    if not path.exists():
        return pd.DataFrame()
    met = pd.read_csv(path)
    met = met[(met["dataset"] == dataset) & met["qc_ok"].astype(bool)]
    return met[~met["region"].isin(cfg["stats"]["exclude_regions"])].copy()


def aim1_metrics(cfg: Config) -> pd.DataFrame:
    """Awake metrics for patients with atlas-localized cortical comparison regions."""
    met = load_metrics(cfg, "r1_awake")
    if met.empty:
        return met
    if "phase" in met.columns:
        met = met[met["phase"] != "aim2_awake"].copy()
    frac = met.groupby("patient")["loc_source"].apply(lambda s: s.isin(["atlas", "curated", "manual"]).mean())
    keep = frac[frac >= cfg["stats"].get("aim1_min_coord_frac", 0.5)].index
    met = met[met["patient"].isin(keep)].copy()
    return met[met["region"].isin({"CM"} | CORTEX)].copy()


def aim2_data(cfg: Config) -> pd.DataFrame:
    """Anesthesia & emergence cohort across Pre-Emergence (ANES) -> Post-Emergence (PACU) -> Awake."""
    d_anes = load_metrics(cfg, "anesthesia")
    if d_anes.empty:
        return d_anes
    d_anes["state_orig"] = d_anes["state"]
    d_anes["state"] = d_anes["state"].map({"ANES": "Pre-Emergence", "PACU": "Post-Emergence"}).fillna(d_anes["state"])
    if "on_target_shaft" in d_anes:
        d_anes = d_anes[_is_true_series(d_anes["on_target_shaft"])]
    d_anes = d_anes[d_anes["region"].isin({"CM"} | CORTEX)].copy()

    anes_pats = sorted(d_anes["patient"].unique())
    d_aw_all = load_metrics(cfg, "r1_awake")
    d_aw_all = d_aw_all[d_aw_all["patient"].isin(anes_pats) & d_aw_all["region"].isin({"CM"} | CORTEX)].copy()
    if not d_aw_all.empty and "phase" in d_aw_all.columns:
        aw_parts = [
            g[g["phase"] == "aim2_awake"] if (g["phase"] == "aim2_awake").any() else g
            for _, g in d_aw_all.groupby("patient")
        ]
        d_aw = pd.concat(aw_parts, ignore_index=True) if aw_parts else d_aw_all
    else:
        d_aw = d_aw_all

    if not d_aw.empty:
        d_aw["state_orig"] = d_aw["state"]
        d_aw["state"] = "Awake"
        if "on_target_shaft" in d_aw:
            ots = _is_true_series(d_aw["on_target_shaft"])
            d_aw = d_aw[ots | (~d_aw["region"].isin({"CM", "Frontal", "Temporal"}))].copy()

    d = pd.concat([d_anes, d_aw], ignore_index=True) if not d_aw.empty else d_anes
    d["region2"] = d["region"]
    return d[d["region2"].isin({"CM"} | CORTEX)].copy()


def load_sleep_metrics(cfg: Config) -> pd.DataFrame:
    p = cfg.deriv("sleep", "sleep_specificity_metrics.csv", mkdir=False)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def align_aim2_for_sleep(cfg: Config, df_sleep: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Load Aim 2 ANES/PACU patient-stage-region means aligned to Aim 3's normalization scale."""
    a2_path = cfg.deriv("specparam", "metrics.csv", mkdir=False)
    if not a2_path.exists() or df_sleep.empty:
        return pd.DataFrame()
    a2 = pd.read_csv(a2_path)
    a2 = a2[
        a2["state"].isin(["ANES", "PACU"])
        & a2["qc_ok"].astype(bool)
        & a2["fit_ok"].astype(bool)
        & a2["region"].isin(REGION_ORDER)
    ].copy()
    valid_pats = set(df_sleep["patient"].unique())
    a2 = a2[a2["patient"].isin(valid_pats)].copy()
    if a2.empty:
        return pd.DataFrame()
    if get_norm_mode(cfg) != "wm_sd" and "pooled_sd_uv" in df_sleep.columns and "rms_hp100_uv" in a2.columns:
        pooled_map = df_sleep.groupby("patient")["pooled_sd_uv"].first().to_dict()
        a2["rms_hp100"] = a2["rms_hp100_uv"] / a2["patient"].map(pooled_map)
    a2 = a2.rename(columns={"state": "stage", "region": "cls"})
    keep_m = list(dict.fromkeys([m for m in list(metrics) + ["rms_hp100_uv"] if m in a2.columns]))
    pm_a2 = a2.groupby(["patient", "stage", "cls"])[keep_m].mean().reset_index()
    cm_keys = set(zip(pm_a2.loc[pm_a2["cls"] == "CM", "patient"], pm_a2.loc[pm_a2["cls"] == "CM", "stage"]))
    return pm_a2[[(p, s) in cm_keys for p, s in zip(pm_a2["patient"], pm_a2["stage"])]].copy()


# ============================================================================= Aim 1
def aim1(cfg: Config) -> dict[str, pd.DataFrame]:
    met = aim1_metrics(cfg)
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in met.columns]
    ref = cfg["stats"]["reference_region"]
    res: dict[str, pd.DataFrame] = {}
    if met.empty or not metrics:
        return res
    met["is_cm"] = (met["region"] == ref).astype(int)

    pr = met.groupby(["patient", "region"])[metrics].mean().reset_index()
    summ = pr.groupby("region")[metrics].agg(["mean", "sem"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.insert(0, "n_patients", pr.groupby("region")["patient"].nunique())
    summ.insert(1, "n_pairs", met.groupby("region").size())
    res["aim1_region_summary"] = summ.sort_values("n_pairs", ascending=False)

    rows, pct_rows = [], []
    cm_patients = sorted(met.loc[met["is_cm"] == 1, "patient"].unique())
    sub = met[met["patient"].isin(cm_patients)]
    for m in metrics:
        d = sub[["patient", "is_cm", m]].dropna()
        fit = _mixedlm(f"{m} ~ is_cm", d) if d["is_cm"].nunique() == 2 else None
        pm = d.groupby(["patient", "is_cm"])[m].mean().unstack().reindex(columns=[0, 1]).dropna()
        w, pw, n = _wilcoxon(pm.get(1, pd.Series(dtype=float)), pm.get(0, pd.Series(dtype=float)))
        rows.append(dict(
            metric=m,
            beta_cm=float(fit.params.get("is_cm", np.nan)) if fit else np.nan,
            se=float(fit.bse.get("is_cm", np.nan)) if fit else np.nan,
            p_lmm=float(fit.pvalues.get("is_cm", np.nan)) if fit else np.nan,
            n_patients=n,
            cm_mean=float(pm[1].mean()) if len(pm) else np.nan,
            other_mean=float(pm[0].mean()) if len(pm) else np.nan,
            n_cm_lower=int((pm[1] < pm[0]).sum()) if len(pm) else 0,
            wilcoxon_W=w,
            p_wilcoxon=pw,
            cohen_dz=_dz(pm[1], pm[0]) if len(pm) else np.nan,
        ))
        for pat, g in sub.groupby("patient"):
            vals = g[m].dropna()
            for _, r in g[g["is_cm"] == 1].iterrows():
                if pd.notna(r[m]) and len(vals) > 1:
                    pct_rows.append(dict(
                        metric=m, patient=pat, pair=r["pair"],
                        percentile=float(ss.percentileofscore(vals, r[m], kind="mean")),
                    ))
    t = pd.DataFrame(rows)
    t["p_lmm_fdr"], t["p_wilcoxon_fdr"] = _fdr(t["p_lmm"]), _fdr(t["p_wilcoxon"])
    res["aim1_cm_vs_rest"] = t

    pct = pd.DataFrame(pct_rows)
    if len(pct):
        res["aim1_cm_percentile"] = (
            pct.groupby("metric")
            .apply(
                lambda g: pd.Series(dict(
                    median_percentile=g["percentile"].median(),
                    n_cm_pairs=len(g),
                    p_vs_50=_wilcoxon(g.groupby("patient")["percentile"].mean() - 50.0)[1],
                )),
                include_groups=False,
            )
            .reset_index()
        )
        res["aim1_cm_percentile_pairs"] = pct

    keep = [r for r, n in sub.groupby("region")["patient"].nunique().items() if n >= 2]
    rc_rows = []
    for m in metrics:
        d = sub[sub["region"].isin(keep)][["patient", "region", m]].dropna()
        if d["region"].nunique() < 2 or ref not in d["region"].values:
            continue
        fit = _mixedlm(f"{m} ~ C(region, Treatment('{ref}'))", d)
        if fit is None:
            continue
        for k in fit.params.index:
            if k.startswith("C(region"):
                rc_rows.append(dict(
                    metric=m, region=k.split("[T.")[-1].rstrip("]"),
                    diff_vs_cm=float(fit.params[k]), se=float(fit.bse[k]), p=float(fit.pvalues[k]),
                ))
    if rc_rows:
        t = pd.DataFrame(rc_rows)
        t["p_fdr"] = _fdr(t["p"])
        res["aim1_region_contrasts"] = t

    res["aim1_peak_presence"] = pd.DataFrame([
        dict(metric=col, **_gee_logit(sub[["patient", "is_cm", col]].dropna(), col))
        for col in met.columns if col.startswith("has_peak_")
    ])
    return res


def aim1_specificity(cfg: Config) -> dict[str, pd.DataFrame]:
    met = aim1_metrics(cfg)
    if met.empty:
        return {}
    met = met[met["patient"].isin(met.loc[met["region"] == "CM", "patient"])]
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in met.columns]
    rows = [
        dict(metric=m, contrast=f"CM vs {name}", **_paired_contrast(met, m, {"CM"}, {name}))
        for m in metrics for name in CORTICAL_ORDER
    ]
    t = pd.DataFrame(rows)
    if t.empty:
        return {}
    t["p_wilcoxon_fdr"], t["p_lmm_fdr"] = _fdr(t["p_wilcoxon"]), _fdr(t["p_lmm"])
    return {"aim1_specificity": t}


# ============================================================================= Aim 2
def aim2(cfg: Config) -> dict[str, pd.DataFrame]:
    met = aim2_data(cfg)
    metrics = [m for m in cfg["stats"]["primary_metrics"] if m in met.columns]
    res: dict[str, pd.DataFrame] = {}
    if met.empty or not metrics:
        return res
    pm = met.groupby(["patient", "state", "region2"])[metrics].mean().reset_index()
    res["aim2_patient_means"] = pm
    comps = [c for c in CORTICAL_ORDER if c in set(met["region2"])]
    rows, inter = [], []

    for comp in comps:
        for m in metrics:
            d = met[met["region2"].isin(["CM", comp])][["patient", "state", "region2", m]].dropna()
            states = [s for s in STATE_ORDER if s in set(d.loc[d["region2"] == comp, "state"])]
            if len(states) >= 2 and "Pre-Emergence" in states and d["region2"].nunique() == 2:
                fit = _mixedlm(
                    f"{m} ~ C(region2, Treatment('{comp}')) * C(state, Treatment('Pre-Emergence'))",
                    d[d["state"].isin(states)],
                )
                if fit is not None:
                    for k in fit.params.index:
                        if k not in ("Intercept", "Group Var"):
                            inter.append(dict(comparator=comp, metric=m, term=k, beta=float(fit.params[k]),
                                              se=float(fit.bse[k]), p=float(fit.pvalues[k])))
                    k_post = f"C(region2, Treatment('{comp}'))[T.CM]:C(state, Treatment('Pre-Emergence'))[T.Post-Emergence]"
                    k_awk = f"C(region2, Treatment('{comp}'))[T.CM]:C(state, Treatment('Pre-Emergence'))[T.Awake]"
                    if k_post in fit.params.index and k_awk in fit.params.index:
                        cov = fit.cov_params()
                        beta_pa = float(fit.params[k_awk] - fit.params[k_post])
                        var_pa = float(cov.loc[k_awk, k_awk] + cov.loc[k_post, k_post] - 2.0 * cov.loc[k_awk, k_post])
                        se_pa = float(np.sqrt(max(var_pa, 0.0)))
                        p_pa = float(2.0 * ss.norm.sf(abs(beta_pa / se_pa))) if se_pa > 0 else np.nan
                        inter.append(dict(
                            comparator=comp, metric=m,
                            term=f"C(region2, Treatment('{comp}'))[T.CM]:C(state, Treatment('Post-Emergence'))[T.Awake]",
                            beta=beta_pa, se=se_pa, p=p_pa,
                        ))
            wide = pm[pm["region2"].isin(["CM", comp])].pivot_table(index=["patient", "state"], columns="region2", values=m)
            if not {"CM", comp} <= set(wide.columns):
                continue
            wide = wide.dropna()
            for st in states:
                if st not in wide.index.get_level_values("state"):
                    continue
                g = wide.xs(st, level="state")
                w, p, n = _wilcoxon(g["CM"], g[comp])
                rows.append(dict(
                    comparator=comp, metric=m, state=st, n_patients=n, patients=",".join(g.index),
                    cm_mean=float(g["CM"].mean()), comp_mean=float(g[comp].mean()),
                    diff=float((g["CM"] - g[comp]).mean()), n_cm_lower=int((g["CM"] < g[comp]).sum()),
                    wilcoxon_W=w, p_wilcoxon=p, cohen_dz=_dz(g["CM"], g[comp]),
                ))

    if rows:
        t = pd.DataFrame(rows)
        t["p_wilcoxon_fdr"] = _fdr(t["p_wilcoxon"])
        res["aim2_by_state"] = t
    if inter:
        t = pd.DataFrame(inter)
        t["p_fdr"] = _fdr(t["p"])
        res["aim2_lmm"] = t

    transitions = [
        ("Pre-Emergence", "Post-Emergence"),
        ("Post-Emergence", "Awake"),
        ("Pre-Emergence", "Awake"),
    ]
    reg_rows = []
    for reg in ["CM"] + comps:
        for m in metrics:
            wide_reg = pm[pm["region2"] == reg].pivot(index="patient", columns="state", values=m)
            for s0, s1 in transitions:
                if s0 in wide_reg.columns and s1 in wide_reg.columns:
                    paired = wide_reg[[s0, s1]].dropna()
                    if len(paired) > 1:
                        deltas = paired[s1] - paired[s0]
                        t_stat, p_t = ss.ttest_1samp(deltas, 0.0)
                        w_stat, p_w, _ = _wilcoxon(paired[s1], paired[s0])
                        reg_rows.append(dict(
                            region=reg, transition=f"{s0} -> {s1}", state_from=s0, state_to=s1,
                            metric=m, n_patients=len(paired), pre_mean=float(paired[s0].mean()),
                            post_mean=float(paired[s1].mean()), delta_slope=float(deltas.mean()),
                            cohen_dz=_dz(paired[s1], paired[s0]), t_stat=float(t_stat), p_ttest=float(p_t),
                            wilcoxon_W=w_stat, p_wilcoxon=p_w,
                        ))
    if reg_rows:
        t_reg = pd.DataFrame(reg_rows)
        t_reg["p_wilcoxon_fdr"] = _fdr(t_reg["p_wilcoxon"])
        t_reg["p_ttest_fdr"] = _fdr(t_reg["p_ttest"])
        res["aim2_regional_state_changes"] = t_reg
    return res


# ============================================================================= Aim 3
def aim3_sleep_stats(df: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Paired Wilcoxon & LMM specificity tests (CM vs Cortex & each lobe) per sleep stage."""
    if df.empty:
        return pd.DataFrame()
    stages = [st for st in SLEEP_STAGES if (df["stage"] == st).any()]
    if metrics is None:
        cand = [
            "periodic_auc", "max_peak_pw", "n_peaks", "pp_theta", "pp_alpha", "pp_beta",
            "exponent", "rms_hp100", "rms_hf_norm", "broadband_sd_norm", "delta_power", "spindle_power",
        ]
        metrics = [m for m in cand if m in df.columns]

    comparators = [("Cortex", set(CORTICAL_ORDER))] + [(c, {c}) for c in CORTICAL_ORDER]
    rows = []
    for st in stages:
        st_df = df[df["stage"] == st]
        for m in metrics:
            for comp_name, comp_set in comparators:
                c = _paired_contrast(st_df, m, {"CM"}, comp_set, col="cls")
                if c.get("n_patients", 0) < 3:
                    continue
                rows.append(dict(
                    stage=st, metric=m, contrast=f"CM vs {comp_name}",
                    n_patients=c["n_patients"], cm_mean=c["mean_1"], comp_mean=c["mean_0"],
                    diff_mean=c["diff"], n_cm_lower=c["n_1_lower"], cohen_dz=c["cohen_dz"],
                    wilcoxon_W=c["wilcoxon_W"], p_wilcoxon=c["p_wilcoxon"],
                    beta_lmm=c["beta_lmm"], p_lmm=c["p_lmm"],
                ))
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_wilcoxon_fdr"] = np.nan
        out["p_lmm_fdr"] = np.nan
        for _, idx in out.groupby("stage").groups.items():
            out.loc[idx, "p_wilcoxon_fdr"] = _fdr(out.loc[idx, "p_wilcoxon"].values)
            out.loc[idx, "p_lmm_fdr"] = _fdr(out.loc[idx, "p_lmm"].values)
    return out


def aim3_sleep_vs_anesthesia_stats(
    pm_sleep: pd.DataFrame,
    pm_anes: pd.DataFrame,
    metrics: list[str],
) -> pd.DataFrame:
    """Pairwise within-subject 7-state comparisons (WAKE/N1/N2/N3/REM vs PACU/ANES) for CM and CM - Cortex."""
    if pm_sleep.empty or pm_anes.empty:
        return pd.DataFrame()
    matched = sorted(set(pm_sleep["patient"]) & set(pm_anes["patient"]))
    if len(matched) < 3:
        return pd.DataFrame()

    pm_comb = pd.concat(
        [pm_sleep[pm_sleep["patient"].isin(matched)], pm_anes[pm_anes["patient"].isin(matched)]],
        ignore_index=True,
    )
    pat_lobes = {
        p: sorted(set(pm_anes.loc[(pm_anes["patient"] == p) & pm_anes["cls"].isin(["Frontal", "Temporal"]), "cls"])) or ["Frontal", "Temporal"]
        for p in matched
    }
    stat_rows = []
    for m in metrics:
        if m not in pm_comb.columns:
            continue
        cm_mat = pd.DataFrame(index=matched, columns=STATES_7, dtype=float)
        diff_mat = pd.DataFrame(index=matched, columns=STATES_7, dtype=float)
        for p in matched:
            for st in STATES_7:
                sub = pm_comb[(pm_comb["patient"] == p) & (pm_comb["stage"] == st)]
                cm_v = sub.loc[sub["cls"] == "CM", m].dropna()
                ctx_v = sub.loc[sub["cls"].isin(pat_lobes[p]), m].dropna()
                if len(cm_v):
                    cm_mat.loc[p, st] = float(cm_v.mean())
                    if len(ctx_v):
                        diff_mat.loc[p, st] = float(cm_v.mean()) - float(ctx_v.mean())
        for view_name, mat in [("CM", cm_mat), ("CM_minus_Cortex", diff_mat)]:
            rows_m = []
            for i in range(len(STATES_7)):
                for j in range(i + 1, len(STATES_7)):
                    s0, s1 = STATES_7[i], STATES_7[j]
                    pair = mat[[s0, s1]].dropna()
                    if len(pair) < 2:
                        continue
                    diff = (pair[s1] - pair[s0]).values
                    sd_d = float(np.std(diff, ddof=1))
                    p_t = float(ss.ttest_1samp(diff, 0.0).pvalue) if sd_d > 0 else 1.0
                    _, p_w, _ = _wilcoxon(pair[s1], pair[s0])
                    rows_m.append(dict(
                        view=view_name, metric=m, state_a=s0, state_b=s1, contrast=f"{s1} vs {s0}",
                        n_patients=len(pair), mean_a=float(pair[s0].mean()), mean_b=float(pair[s1].mean()),
                        diff_b_minus_a=float(diff.mean()), cohen_dz=_dz(pair[s1], pair[s0]),
                        p_ttest=p_t, p_wilcoxon=p_w,
                    ))
            if rows_m:
                qs = _fdr([r["p_ttest"] for r in rows_m])
                for r, q in zip(rows_m, qs):
                    r["p_ttest_fdr"] = float(q)
                stat_rows.extend(rows_m)
    return pd.DataFrame(stat_rows)


# ============================================================================= run
def run_all(cfg: Config, aims: tuple[int, ...] = (1, 2, 3)) -> dict[str, pd.DataFrame]:
    out_dir = cfg.deriv("stats", "x").parent
    results: dict[str, pd.DataFrame] = {}
    if 1 in aims:
        results.update(aim1(cfg))
        results.update(aim1_specificity(cfg))
    if 2 in aims:
        results.update(aim2(cfg))

    lines = ["# cm_light statistics summary", ""]
    for name, df in results.items():
        df.to_csv(out_dir / f"{name}.csv", index=(name == "aim1_region_summary"))
        if name.endswith("_pairs") or name == "aim2_patient_means":
            continue
        lines += [f"## {name}", "", df.round(4).to_markdown(index=(name == "aim1_region_summary")), ""]

    if 3 in aims:
        df_sleep = load_sleep_metrics(cfg)
        if not df_sleep.empty:
            sleep_dir = cfg.deriv("sleep", "x").parent
            st_df = aim3_sleep_stats(df_sleep)
            st_df.to_csv(sleep_dir / "sleep_specificity_stats.csv", index=False)
            results["aim3_sleep_specificity"] = st_df
            lines += ["## aim3_sleep_specificity", "", st_df.round(4).to_markdown(index=False), ""]

            primary_m = [m for m in cfg["stats"]["primary_metrics"] if m in df_sleep.columns]
            pm_sleep = df_sleep.groupby(["patient", "stage", "cls"])[primary_m].mean().reset_index()
            pm_anes = align_aim2_for_sleep(cfg, df_sleep, primary_m)
            s7 = aim3_sleep_vs_anesthesia_stats(pm_sleep, pm_anes, primary_m)
            if not s7.empty:
                s7.to_csv(sleep_dir / "sleep_vs_anesthesia_stats.csv", index=False)
                results["aim3_sleep_vs_anesthesia"] = s7

    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("stats written to %s", out_dir)
    return results

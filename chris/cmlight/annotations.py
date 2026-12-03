"""Annotation handling: recording gaps, exclusion intervals, and anesthesia state-window proposals."""
from __future__ import annotations

import re

import pandas as pd

Interval = tuple[float, float]


def merge_intervals(iv: list[Interval], gap: float = 0.0) -> list[Interval]:
    iv = sorted((float(a), float(b)) for a, b in iv if b > a)
    out: list[list[float]] = []
    for a, b in iv:
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def recording_off_intervals(ann: pd.DataFrame, duration: float) -> list[Interval]:
    """Periods between 'Stop Recording' and the next 'Start Recording'."""
    ev = ann[ann["description"].str.contains(r"^(?:start|stop) recording", case=False, regex=True)]
    ev = ev.sort_values("onset")
    off, state, t_off = [], "on", None
    if len(ev) and ev.iloc[0]["description"].lower().startswith("start") and ev.iloc[0]["onset"] > 1.0:
        state, t_off = "off", 0.0
    for _, r in ev.iterrows():
        d = r["description"].lower()
        if d.startswith("stop") and state == "on":
            state, t_off = "off", r["onset"]
        elif d.startswith("start") and state == "off":
            off.append((t_off, r["onset"]))
            state = "on"
    if state == "off":
        off.append((t_off, duration))
    return merge_intervals(off)


def exclusion_intervals(
    ann: pd.DataFrame,
    duration: float,
    rules: list[dict],
    spike_pattern: str | None = None,
    spike_pad: float = 0.5,
    merge_gap: float = 60.0,
) -> list[Interval]:
    """Intervals to exclude: recording gaps + rule-matched annotations (+ optional spikes)."""
    iv = list(recording_off_intervals(ann, duration))
    rule_iv = []
    for rule in rules or []:
        m = ann["description"].str.contains(rule["pattern"], case=False, regex=True)
        for _, r in ann[m].iterrows():
            rule_iv.append((
                max(0.0, r["onset"] - rule.get("pad_before", 0)),
                min(duration, r["onset"] + max(r["duration"], 0) + rule.get("pad_after", 0)),
            ))
    iv += merge_intervals(rule_iv, gap=merge_gap)
    if spike_pattern:
        m = ann["description"].str.contains(spike_pattern, case=False, regex=True)
        for _, r in ann[m].iterrows():
            iv.append((max(0.0, r["onset"] - spike_pad), r["onset"] + max(r["duration"], 0) + spike_pad))
    return merge_intervals(iv)


def _clean_window(
    excl: list[Interval],
    t0: float,
    t1: float,
    need: float,
    backward: bool = False,
    min_seg: float = 60.0,
):
    segs, cur = [], t0
    for a, b in merge_intervals(excl):
        if b <= t0 or a >= t1:
            continue
        if a > cur:
            segs.append((cur, min(a, t1)))
        cur = max(cur, b)
    if cur < t1:
        segs.append((cur, t1))
    segs = [s for s in segs if s[1] - s[0] >= min_seg]
    if not segs:
        return None
    acc = 0.0
    seq = reversed(segs) if backward else segs
    for a, b in seq:
        length = b - a
        if acc + length >= need:
            if backward:
                return (b - (need - acc), segs[-1][1])
            return (segs[0][0], a + (need - acc))
        acc += length
    return (segs[0][0], segs[-1][1])


def propose_state_windows(
    ann: pd.DataFrame,
    duration: float,
    phase: str,
    excl: list[Interval],
    window_min: float,
    awake_keywords: list[str],
) -> list[dict]:
    """Propose ANES / PACU windows for an anesthesia/emergence recording."""
    need = window_min * 60
    out = []
    if phase in ("emergence", "anesthesia_and_pacu"):
        w = _clean_window(excl, 0.0, duration, need)
        if w:
            out.append(dict(state="ANES", tmin=w[0], tmax=w[1], method="earliest_clean"))
    if phase in ("pacu", "anesthesia_and_pacu"):
        pat = "|".join(re.escape(k) for k in awake_keywords)
        aw = ann[ann["description"].str.contains(pat, case=False, regex=True)] if pat else ann.iloc[:0]
        t_aw = float(aw["onset"].min()) if len(aw) else None
        if phase == "anesthesia_and_pacu" and out and t_aw is not None and t_aw < out[0]["tmax"]:
            t_aw = None
        if t_aw is not None:
            w = _clean_window(excl, t_aw, duration, need)
            method = f"from_awake_annotation@{t_aw / 60:.1f}min"
        else:
            w = _clean_window(excl, 0.0, duration, need, backward=True)
            method = "latest_clean"
        if w:
            out.append(dict(state="PACU", tmin=w[0], tmax=w[1], method=method))
    return out

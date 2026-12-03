"""Configuration loading, normalization-mode helpers, and path resolution."""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.example.yaml"


class Config(dict):
    """Dict with attribute access and repo-relative path resolution."""

    def __getattr__(self, item):
        try:
            v = self[item]
        except KeyError as e:
            raise AttributeError(item) from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def path(self, key: str) -> Path:
        raw = self["paths"][key]
        p = Path(raw)
        return p if p.is_absolute() else REPO_ROOT / p

    def opt_path(self, key: str) -> Path | None:
        raw = self.get("paths", {}).get(key)
        if not raw:
            return None
        p = Path(raw)
        return p if p.is_absolute() else REPO_ROOT / p

    def deriv(self, *parts: str, mkdir: bool = True) -> Path:
        """Path inside the configured derivatives directory (created on demand)."""
        p = self.path("derivatives").joinpath(*parts)
        if mkdir:
            (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
        return p

    def fig_dir(self, mkdir: bool = True) -> Path:
        """Output directory for generated figures."""
        p = self.opt_path("figures") or self.deriv("figures", mkdir=False)
        if mkdir:
            p.mkdir(parents=True, exist_ok=True)
        return p


def get_norm_mode(cfg: dict) -> str:
    """Resolve active normalization mode: 'wm_sd' (default), 'channel_sd', 'pooled_sd', or 'none'."""
    pp = cfg.get("preprocessing", {})
    mode = pp.get("normalize_mode")
    if mode:
        return str(mode).strip().lower()
    return "channel_sd" if pp.get("normalize_channel_sd") else "none"


def norm_label(mode: str, compact: bool = False) -> str:
    """Human-readable label describing the active normalization scheme."""
    if mode == "wm_sd":
        return "WM-SD norm" if compact else "WM-SD normalized"
    if mode == "channel_sd":
        return "channel-SD norm" if compact else "channel-SD normalized"
    if mode == "pooled_sd":
        return "pooled-SD norm" if compact else "pooled-SD normalized"
    return "unnormalized"


def load_config(path: str | Path | None = None) -> Config:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh))


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("mne", "fooof", "specparam", "matplotlib", "nibabel", "yasa"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

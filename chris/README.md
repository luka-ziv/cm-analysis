# cm_light — Reproducible SEEG Analysis Pipeline (Aims 1–3)

Minimal, self-contained stereo-EEG pipeline testing whether the centromedian nucleus of the thalamus (**CM**) exhibits reduced periodic oscillatory activity relative to cerebral cortex across:

- **Aim 1 (Awake):** CM vs. six cortical macro-regions (`Frontal`, `Parietal`, `Temporal`, `Occipital`, `Insula`, `Cingulate`).
- **Aim 2 (Anesthesia & Emergence):** Within-subject trajectories across `Pre-Emergence (ANES)` → `Post-Emergence (PACU)` → `Awake`.
- **Aim 3 (Overnight Sleep):** Within-subject comparison across `WAKE`, `N1`, `N2`, `N3`, and `REM` (plus matched 7-state comparison with `PACU` and `ANES`).

## Installation

```bash
conda env create -f environment.yml
conda activate cm_light
```

Or with `pip` (omit `[brain3d]` if you only need 2D analysis/figures):

```bash
pip install -e ".[brain3d,dev]"
```

Download the 1 mm **AAL3** atlas (`AAL3v1_1mm.nii.gz` and `AAL3v1_1mm.nii.txt`) into `atlases/`.

## Quick Start

1. Copy the anonymized templates and point them to your local EDF recordings:
   ```bash
   cp config/config.example.yaml config/config.yaml
   cp config/sleep_cohort.example.yaml config/sleep_cohort.yaml   # if running Aim 3
   ```
2. Run the synthetic sanity tests first (no patient data required):
   ```bash
   python tests/test_synthetic.py   # or: pytest -q
   ```
3. Run the full pipeline across Aims 1–3 (white-matter SD normalization by default):
   ```bash
   python run.py --config config/config.yaml --aims 1 2 3 --steps all
   ```

### Useful CLI Options

```bash
# Run Aims 1 & 2 only, skipping optional 3D brain maps
python run.py --config config/config.yaml --aims 1 2 --steps all --skip-3d

# Re-run with per-channel / patient-pooled SD normalization into a separate config
python run.py --config config/config.yaml --norm channel_sd --steps psd fit sleep stats figures

# Re-run statistics and figures only from cached derivatives
python run.py --config config/config.yaml --steps stats figures brain3d
```

## Pipeline Overview

| Step | Module | Outputs (`derivatives/`) |
|---|---|---|
| `manifest` | `cmlight.pipeline.build_manifest` | `manifest/recordings.csv`, `exclusions/*.json` |
| `localize` | `cmlight.pipeline.localize` | `localization/contacts.csv`, `pairs.csv`, `region_counts.csv` |
| `psd` | `cmlight.pipeline.compute_psds` | `psd/<rec>__<state>.npz` (Welch PSD + native 100–450 Hz HP RMS + WM SD) |
| `fit` | `cmlight.pipeline.fit_spectra` | `specparam/metrics.csv`, `*_model.npz` (1–45 Hz FOOOF/specparam) |
| `sleep` | `cmlight.sleep.run_sleep_cohort` | `sleep/sleep_specificity_metrics.csv`, `sleep_specificity_summary.csv` |
| `stats` | `cmlight.stats.run_all` | `stats/*.csv`, `stats/summary.md`, `sleep/sleep_specificity_stats.csv` |
| `figures` | `cmlight.plots.make_all` | 2D publication figures (`.png` + `.pdf`) for Aims 1–3 & QC |
| `brain3d` | `cmlight.brain3d.render_all` | Optional 3D `fsaverage5` cortical + cutaway thalamic CM surface maps |

## Key Signal-Processing & Statistical Methods

- **Montage & Localization:** Adjacent-contact bipolar derivations (`n, n+1`) along each SEEG shaft, localized at the pair midpoint in MNI space using AAL3 (1 mm). Optional curated CM/VS contact CSVs and manual overrides (`config/region_overrides.csv`) take precedence.
- **Normalization (`preprocessing.normalize_mode`):**
  - `wm_sd` *(default)*: Divides every bipolar channel in a recording by the recording-level median clean broadband SD of QC-passing, MNI-verified white-matter (`WM`) bipolar pairs (excluding open/broken leads with `SD >= 500 µV`). Recordings without MNI WM contacts are excluded.
  - `channel_sd` / `pooled_sd`: Divides each Aims 1–2 channel by its own clean broadband SD (and Aim 3 sleep channels by region-balanced patient-pooled SD).
  - `none`: Retains physical microvolt units.
- **Spectral Parameterization:** Polyphase resample to `256 Hz`, `60 Hz` harmonic notch, `0.5 Hz` high-pass, `4 s` non-overlapping epochs with annotation/spike and MAD peak-to-peak rejection, Welch PSD (`2 s` Hann, 50% overlap), and `1–45 Hz` fixed-aperiodic FOOOF parameterization (`periodic_auc`, `max_peak_pw`, `n_peaks`, `pp_theta`, `pp_alpha`, `pp_beta`, `exponent`).
- **High-Frequency Control (`rms_hp100`):** Computed directly on native-rate (`≥ 1024 Hz`) bipolar signals via `60 Hz` harmonic notch + zero-phase `100–450 Hz` FIR bandpass over the exact same clean `4 s` epochs.
- **Statistics:** Random-intercept linear mixed models (`metric ~ predictor + (1 | patient)`), patient-level paired Wilcoxon signed-rank tests, Cohen's $d_z$, GEE logistic models for peak presence, and Benjamini–Hochberg FDR correction.

## Expected Input Schemas

- **Labels CSV (`*.labels.csv`):** Columns `Label` (or `Pinbox`), `Type` (`SEEG`/`EEG`/etc.), `DataValid` (`TRUE`/`FALSE`), and MNI coordinates (`mni_x`/`mni_y`/`mni_z` or `LocX`/`LocY`/`LocZ`).
- **Anesthesia Audit CSV (`paths.anesthesia_audit`):** Columns `patient`, `phase` (`emergence` | `pacu` | `anesthesia_and_pacu`), `edf_path`.
- **Sleep Cohort YAML (`paths.sleep_cohort`):** See [`config/sleep_cohort.example.yaml`](config/sleep_cohort.example.yaml).

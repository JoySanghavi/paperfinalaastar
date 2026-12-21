# Joint gain calibration and 21-cm power-spectrum inference — SKA-Low AA*

A radio interferometer does not see the sky directly: every baseline (pair of stations i, j)
measures the sky's Fourier transform at one point of the UV plane, multiplied by the unknown
complex gains of its two stations, g_i g_j*. This project asks: **can the 21-cm power spectrum of
the sky be inferred while the antenna gains are still unknown**, i.e. calibrating and doing
science in one step?

It does this with **simulation-based inference** ([falcon](https://pypi.org/project/falcon-sbi/)):
a simulator of the sky and of SKA-Low AA* produces many mock observations; neural networks learn
from them the posterior of the gains (from a calibrator observation) and of the power-spectrum
parameters (from the observed sky, marginalising over the gains). A Fisher forecast gives an
independent check of the power-spectrum errors.

| | |
|---|---|
| Instrument | SKA-Low AA*, 307 stations (46 971 baselines), one 4 h track of 30 s integrations, z = 9 |
| Sky grid | 128 × 128 pixels over 512 cMpc (4 Mpc pixels); UV tracks pre-computed in `src/paddedAAstar_4_30_9_128_512.pth` |
| Science sky | 21-cm brightness temperature T_b = 26.60 (1 + δ) mK (Planck 2018, z = 9, fully neutral, T_S ≫ T_CMB), δ a Gaussian field with a broken power law |
| Cosmology | Planck 2018: h = 0.674, Ω_m = 0.315, Ω_b = 0.0492, Y_p = 0.2454 (`src/settings.py`); D_c(9) = 9401 Mpc |
| Parameters | `pw` = [log10 A, n1, n2, log10 k_break] (power spectrum); `z` = 212 numbers, one (r, θ) pair per uncalibrated station with r ~ normal(0, 0.15) and θ ~ normal(0, 0.5) [rad] (1.0 in run_11; falcon priors; run_08 used θ ~ uniform(−π, π), whose wrap-around at ±π the Gaussian estimator never learned), mapped to its gain g = (1 + r) e^{iθ} (`func.z_to_gains`; z = 0 is unit gain), for 106 uncalibrated stations (station 0 is the reference, g = 1; no known stations, g = 1; stations 107–306 are off, g = 0; layout in `src/settings.py`) |
| Calibrator | a point-like source (0.3 px Gaussian, 2.7 × 10⁵ mK ≈ 0.03 Jy; 2.7 mK in run_01–run_11) at the beam centre with a known model |
| Observations | `V_ref` (calibrator visibilities on the 107 stations that are on, 107 × 107: `settings.ON_ANT`) and `pk_cal` (P(k) of the calibrated science image, 2 UV subsets × 50 k-bins; the observation is calibrated with the exact true gains) |
| Noise | thermal noise is **on**: 0.993 Jy = 6.91 × 10⁴ mK per 30 s visibility (one 227 kHz channel), 4.37 × 10³ mK after 250 days (1000 h); see [Thermal noise](#thermal-noise). It was off up to run_11; run_19 was trained with 0.199 Jy (the data/ of git commit 116e6e1) |
| falcon | `config.yml` is written for **falcon-sbi 0.5.x** (checked with 0.5.1); it no longer runs on 0.4.1. See [falcon version](#falcon-version) |
| Status | Training runs go to `output/<run>/`, named by you (the notebooks and tests take the folder name, see [Typical workflows](#typical-workflows)). The [results below](#results-of-an-earlier-run) are from an earlier run at the previous truth and priors (falcon 0.4.1); a run of the current set-up (antenna layout, k_break = 0.10 Mpc⁻¹) gives the current numbers |

---

## What is in this folder

```
config.yml               falcon graph: which node simulates what, the priors, the two estimators,
                         the embedding networks, buffer and sampling settings
README.md                this file
environment.yml          the conda environment (pinned versions), see [Quick start](#quick-start)

src/                     the simulator (falcon imports it via config.yml `paths.imports`)
  settings.py            THE place to change the set-up: grid, box, z, antennas, noise, calibrator,
                         true parameters and seeds. Every script and notebook reads its numbers here
  functionlistnew.py     simulation library: gains, FFT conventions, sky model, UV gridding,
                         dense (per-baseline) path, P(k) estimator. No falcon dependency
  model.py               one class per falcon graph node, wiring functionlistnew into the graph
  embedding.py           the networks that compress V_ref and pk_cal before the estimators
  gain_formats.py        reads any run's z samples as gains, in the gain format that run was trained
                         with (square / polar_warp / r_theta / r_theta_normal, from its config.yml)
  paddedAAstar_4_30_9_128_512.pth   UV tracks of all baselines (FFT-ordered pixel, 30 s counts)
  skalow_AAstar_layout.txt          station positions the tracks were made from

data/                    the mock observation falcon conditions on, and its truth (all *.npy),
                         written by scripts/gen_mock_data.py; mock_device.npy records the device
  test/                  dirty images with true / unit / slightly wrong gains, from
                         scripts/gen_test_dirty_images.py (nothing else reads them)
scripts/
  gen_mock_data.py       makes data/ with the same simulator nodes falcon trains on
  gen_test_dirty_images.py   one mock observation imaged uncalibrated, calibrated and corrected -> data/test/
  plot_pipeline.py       a figure of every simulator stage + 16 value checks -> figures/pipeline_plots/
  plot_reference.py      how the instrument sees the calibrator -> figures/ref_calibrator_view.png
  plot_gain_posteriors.py    the gain figures of plot_posteriors.ipynb for several runs, written as
                         output/<run>/*_script_generated.{pdf,png}

fisher/                  independent Fisher forecast of the pw errors (fixed, known gains)
  fisher_forecast.py     Monte-Carlo covariance + gradients of the band powers -> fisher_results.npz
  fisher_config.py       the forecast knobs (DATA_SPACE, FISHER, WITH_PRIOR), shared
  fisher_assembly.py     the Fisher-matrix maths, shared by the script and the notebook
  fisher_analysis.ipynb  checks of the forecast and the comparison with the SBI posterior of a run
                         (RUN_NAME in its first code cell)
  fisher_results.npz     the stored forecast

notebooks/               analysis
  plot_posteriors.ipynb  posterior of a run (RUN_NAME in its first cell): corner plots, gain
                         marginals and accuracy, buffer/posterior GIFs. Works for every run: the
                         gain format of z (square / polar_warp / r_theta / r_theta_normal, src/gain_formats.py) is
                         read from the run's own config.yml and printed; truth comparisons only
                         when it matches the current config.yml (data/ holds that truth)
  imageanalysis.ipynb    image reconstruction from the observed UV maps (true / no / self-cal gains)
  reference_calibrator.ipynb   how much of the calibrator each baseline sees, for several widths
  noise.ipynb            radiometer equation -> NOISE_STD for settings.py; signal vs noise in pk_obs
  noiseclaude.ipynb      the NOISE_STD of settings.py from the SKAO AA* station sensitivity (section 2b),
                         and the calibrator flux needed for a usable V_ref
  Antennaedebug.ipynb    exploratory: self-contained copy of the simulator, gain /
                         switched-off-antenna effects
  codetest.ipynb         independent check: data/ rebuilt step by step in plain numpy (no src/ imports;
                         UV tracks from the station layout, explicit DFTs with the phase centre written
                         out, x/y and FFT-order tests), data | mine | difference plot per stage,
                         asserts agreement with data/ to float32 precision

figures/                 figures of scripts/ and notebooks/ (pipeline_plots/, calibrator, S_ref);
                         truth_and_priors/ (true sky, P(k), prior skies) and layout/ (antenna layout
                         and the choice of the 107-station sub-array) have no script in this folder
tests/                   unittest suite, see [Tests](#tests)
output/<run>/            falcon runs, one folder each, named by you: config.yml, graph/ (trained
                         networks, logs), buffer/ (training-buffer snapshots), samples/posterior/,
                         wandb/, the analysis plots. NOT in the git repository (see below)
```

**`output/` is not version-controlled** (`.gitignore`; a run is several GB). A fresh clone has the
simulator, `data/`, the Fisher bundle and the figures, but no trained run: `TestRun` is skipped,
and `notebooks/plot_posteriors.ipynb` and `fisher/fisher_analysis.ipynb` (its SBI comparison) need a
run — either a copy of a run folder from the original machine or a new `falcon launch`.

---

## How the pipeline works

### 1. The simulator (`config.yml` + `src/model.py`)

```
z ──► gains ─────────────────────────────────────────────────► V_ref            [observed]
            └──► stacked_uv ──┐                                  (G S_ref G† + N)
                              ├──► tracked_uv ──► normed_tracked_uv ──┐
pw ──► df ──► bt ──► image ──► uvimage ──┘                            ├──► x
       └──► pk_df              └──► noiseimage ──────────────────────┘    │
                              (x, uvimage, stacked_uv, gains) ──► x_cal ──► obsx_cal ──► pk_cal [observed]
```

| Node | Class | What it is |
|---|---|---|
| gains | `GainsFromZ` | station gains: 1 for reference and known, (1 + r) e^{iθ} = `func.z_to_gains(z)` for the 106 uncalibrated, 0 for the 200 off |
| stacked_uv | `UVTracksFromGains` | for each of the 2 UV subsets: Σ over baselines and track of t · g_i g_j* per UV pixel |
| df / bt / image | `DensityFromPw` / `BrightnessFromDensity` / `SkyImageFromBrightness` | δ from the power spectrum, then T_b = 26.60 (1 + δ) mK |
| uvimage | `UVSkyFromImage` | Fourier transform of the sky, phase centre at the beam centre |
| tracked_uv / normed_tracked_uv | `TrackedUVFromSky` / `NormalisedUV` | the sampled sky, divided by the integrations per pixel |
| noiseimage | `ThermalNoiseUV` | thermal noise, NOISE_STD / √n per pixel, Hermitian |
| x | `VisibilitiesWithNoise` | observed UV maps |
| x_cal / obsx_cal | `CalibratedUV` / `DirtyImageFromUV` | x with **every visibility corrected** by 1 / (ĝ_i ĝ_j*) before gridding, ĝ = the **batch-mean gains** (unsampled pixels 0), and its "corrected" image. Closed form per pixel (n = integrations): Ĩ · uv(g/ĝ)/n + β (x − Ĩ · uv(g)/n) + √resvar · ε, with β = uv(1/ĝ)/n and resvar = σ²/n² · (uv(1/ĝ, square) − \|uv(1/ĝ)\|²/n): the signal is corrected per visibility, the noise is the part of x's noise that the correction keeps (so x_cal is correlated with x, as in a real observation) plus the part it cannot be predicted from x. Matches an explicit per-frame observation (`model.observe_per_frame`) in signal, variance and covariance with x. Each sample keeps a residual g / ĝ; calibrating with its own gains gives Ĩ exactly. The old pixel-level x / [uv(ĝ)/n] (`func.calibrate_uv`, ~20 % more noise variance on average) is `PixelCalibratedUV` |
| pk_cal | `PkFromDirtyImage` | P(k) of each subset's corrected image — **Stage-2 data** |
| V_ref | `ReferenceVisFromGains` | g_i S_ref[i,j] g_j* + noise — **Stage-1 data**. Stored only on the stations that are on (`settings.ON_ANT`, sorted by station index; 107 × 107): V_ref[a, b] is baseline (ON_ANT[a], ON_ANT[b]), so the i < j order and Hermitian structure are kept; baselines with an off station are always 0 and dropped. `func.on_positions` maps a station index to its row; `data/ON_ANT.npy` holds the mapping |
| pk_df | `PkFromDensity` | P(k) of δ (diagnostic only) |

`obsx` / `pk_obs` (the uncalibrated dirty image and its P(k); Stage-2 data in run_01–run_08) are commented out in config.yml: falcon stores every node's output for every sample, so unused nodes only cost buffer memory. `scripts/gen_mock_data.py` still writes `data/obsx_obs.npy` and `data/pk_obs.npy`.

The instrument appears in two equivalent forms:

* **UV-map path (science).** Each baseline's track is gridded with its gain product; a pixel's
  value is the mean over all integrations that land in it. Many baselines share a pixel, so the
  science data mix the gains of many stations.
* **Dense path (calibration).** `SkyMatrixGenerator` gives one value per baseline,
  S[i, j] = mean of the sky over that baseline's track. Baseline (j, i) is tracked on its own,
  along the mirrored track at −u (as the UV maps grid it); for a real sky S comes out Hermitian to
  FFT round-off without being forced to. The noise of (j, i) is the conjugate of (i, j)'s: it is the
  same correlator product. The gains are constant over the 4 h, so V[i, j] = g_i S[i, j] g_j* exactly. `S_ref` is the calibrator through this path; with
  S_ref known, the reference row V_ref[r, j] = S_ref[r, j] conj(g_j) (r in `REF_ANT`, g_r = 1)
  fixes every uncalibrated gain.

Off stations (`OFF_ANT`) are switched off in both paths: their baselines have g_i g_j* = 0 and
add no integrations, so they carry no signal and no noise and do not count in the normalisation.

20 246 of the 46 971 baselines are longer than the box resolves (≳ 2.5 km) and never land on the
grid; 26 725 land on it, covering 76.5 % of the 128² UV cells with every station on. With the
default layout (stations 107–306 off) 5 671 baselines are observed — all pairs among stations
0–106 — covering 11.8 % of the cells; the k-bins with data span 0.013–0.33 Mpc⁻¹.

### 2. What falcon learns (`config.yml`)

| Stage | Posterior | Data | Estimator | Embedding |
|---|---|---|---|---|
| 1 — calibration | q(z \| V_ref) | calibrator visibilities | full-covariance Gaussian (`GaussianFullCov`) | `VRefAmpPhaseEmbedding`: [\|v\|, arg v] of the 106 observed reference-row baselines v to the uncalibrated stations (V_ref only, no S_ref), affine in z, normalised with frozen constants (`data/vref_norm.npz`); MLP hidden_dim 1024 (run_09: `VRefPolarEmbedding` [\|v\|, cos arg v, sin arg v] with hidden_dim 256 left θ near the prior) |
| 2 — science | q(pw \| pk_cal) | P(k) of the calibrated image | normalising flow (MAF) | `PkEmbedding`: MLP(log10 pk_cal normalised per bin with frozen constants, `data/pk_cal_norm.npz`), no V_ref; `mlp: linear_out` (Linear–GELU–Linear–GELU–Linear, no LayerNorm, linear output; runs 01–16: `layernorm`, Linear–GELU–LayerNorm–Linear–GELU) (run_01–run_08: `PkVRefEmbedding` on pk_obs + V_ref) |

Both are trained together on simulations drawn from the priors in `config.yml` (pw uniform,
ranges in the comments there; z: r ~ normal(0, 0.15), θ ~ normal(0, 0.5)) and then sampled at the mock observation of `data/`.
Stage 2 sees only the calibrated P(k): the training simulations are calibrated with one gain
estimate per batch, ĝ = mean |g| · exp(i arg mean g) (`func.batch_gain_estimate`; ≈ the Stage-1
posterior mean once z is drawn from it; a plain complex mean would shrink when the phases scatter),
so the flow learns the effect of the residual calibration errors. The initial buffer
(min_samples + validation_samples) is always drawn from the prior: ĝ ≈ the prior-median gains,
weakly calibrated pk_cal. pk_cal keeps changing while Stage 1 learns, so pw early stopping is off
(`early_stop_patience` = `max_epochs` = 600; run_08 stopped at epoch 71).
`buffer.max_samples` = 16384 evicts those training samples after ~32 rounds of resimulation (512 each). The observation is calibrated with the exact true gains (perfect cancellation), so it sits at
the zero-error edge of what the simulations contain.

### 3. The mock observation (`scripts/gen_mock_data.py`)

The truth lives in `src/settings.py`: `TRUE_PW = (1.0, −0.5, −2.0, −1.0)` (pixel rms σ_δ = 0.21,
σ_T = 5.7 mK, k_break = 0.10 Mpc⁻¹, inside the sampled k-range 0.013–0.33 Mpc⁻¹), the density-field
seed `TRUE_FIELD_SEED = 54`, and the gain parameters z = a prior draw (seed 99; r ~ N(0, 0.15), θ ~ N(0, 0.5), not shrunk; true gains `func.z_to_gains(true_z)`). The script runs the
same graph nodes falcon trains on and writes the observed `pk_cal_obs.npy`, `V_ref_obs.npy`, the
intermediate products (`pk_obs`, `x_obs`, `obsx_obs`, `x_cal_obs`, `obsx_cal_obs`, `image`, `S_ref`, `S_obs`, `V_dense_obs`) and the truth
(`true_*.npy`). `x_obs` and `x_cal_obs` come from one explicit per-frame observation
(`model.observe_per_frame`: every 30 s integration of every baseline gets its own thermal noise,
seed `OBS_NOISE_SEED` on a CPU generator): `x_obs` is these visibilities gridded, `x_cal_obs` the
same visibilities each corrected with the exact true gains and then gridded. It also writes the frozen input normalisation of the two embeddings,
`vref_norm.npz` and `pk_cal_norm.npz` (per-feature mean and std of `[|v_j|, arg v_j]` and of
log10 pk_cal over 128 prior-predictive simulations with their own seed, drawn after the
observation): every simulation and the observation are mapped with the same `(x − mu) / sd`, so
absolute levels such as log A and the gain amplitudes are kept.

**Random streams.** `src/` calls `torch.manual_seed(42)` at import and falcon never seeds, so every
falcon node (one Ray process each) would start from the same random numbers: the density field,
the thermal noise, the V_ref noise and the z proposals would reuse one stream (seen on an A100:
identical prefixes). The stochastic nodes therefore get `fresh_seed: true` in config.yml (df,
noiseimage, V_ref, x_cal: `func.fresh_seed()` reseeds from OS entropy) and `src/embedding.py`
reseeds the same way at import. Scripts and tests build the nodes without it and seed explicitly,
so they stay reproducible.

### 4. The independent check (`fisher/`)

`fisher_forecast.py` draws 5000 sky realisations at the true parameters, pushes them through the
same instrument with the **true, fixed gains**, and builds the covariance of the band powers of
both UV subsets (concatenated: the `pk_cal` Stage 2 sees, calibrated with the true gains) and their
gradients (finite differences with common random numbers) — the Gaussian Cramér–Rao bound on pw from
the same data, with the thermal noise of `src/settings.py`. It is the limit for known gains: the SBI
widths approach it as far as Stage 1 recovers the gains. The stored `fisher_results.npz` is for the
current set-up (0.993 Jy noise) with `FISHER = "both_analytic"`, which assumes cosmic variance only;
with noise on, `"both_numeric"` is the right choice (see [Notes](#notes-and-known-limitations)).

The pw priors (`config.yml`) are sized from the forecast and from the field's pixel rms
σ_δ(pw) = (Σ_k P(k) / (dx dy N²))^½: 95 % of prior draws have σ_δ < 0.4, but the corner
(log A, n1, n2, log k_b) = (1.3, −1.5, −1.0, −0.5) reaches σ_δ = 1.06, with 17 % of its pixels below
δ = −1 (14 % of draws have at least one such pixel). `DensityField2D.sample_field` therefore clips δ
at −1 (T_b ≥ 0, a clipped pixel is empty); the true realisation has min δ = −0.75 and is unclipped.
The log10 k_break prior [−1.5, −0.5] (0.03–0.32 Mpc⁻¹) lies inside the sampled k-range, truth in
the middle. How many Fisher σ the priors span is to be re-checked with the new forecast (the
earlier set-up had the truth ≥ 5.3 σ from every edge).

---

## Results of an earlier run

> **Historical.** These numbers come from an earlier run (then called `run_04`; its output folder has
> since been replaced) trained at the **previous truth** (−1.8, −2.0, −3.0, −0.3) with the previous
> priors, tracks and T_b, and with falcon 0.4.1. They describe that set-up, not the current one.

**Power spectrum (Stage 2)** — `fisher/fisher_analysis.ipynb`, `notebooks/plot_posteriors.ipynb`:

| parameter | truth | SBI median ± 1σ | Fisher σ | Fisher / SBI | (median − truth) / σ |
|---|---|---|---|---|---|
| log10 A | −1.800 | −1.862 ± 0.049 | 0.051 | 1.04 | −1.26 |
| n1 | −2.000 | −2.029 ± 0.040 | 0.042 | 1.05 | −0.72 |
| n2 | −3.000 | −3.108 ± 0.119 | 0.102 | 0.86 | −0.91 |
| log10 k_break | −0.300 | −0.274 ± 0.020 | 0.021 | 1.05 | +1.32 |

The Fisher column is the earlier forecast (subset-averaged band powers, old tracks and T_b); the
current `fisher/fisher_forecast.py` uses both subsets' band powers and must be compared with a
retrained run. The SBI errors match that fixed-gain Fisher forecast within ~15 %, and the medians lie within
1.3σ of the truth (one sky realisation, so ~1σ offsets are expected): marginalising over the
212 gain parameters costs little when the noise is off.

**Gains (Stage 1)** — the posterior medians track the true gains well (correlation 0.98, rms
error 0.075), but the widths are **~2× too wide**: the truth falls inside the 68 % interval for
99 % of the 212 parameters. With noise off the gains are exactly recoverable from V_ref (the
closed form and `imageanalysis.ipynb` recover them to 10⁻⁸), so this is a training limit, not
information: do not quote these widths as calibration precision. (Computed in
`plot_posteriors.ipynb`, "Gain posterior vs truth".)

**Imaging** — `imageanalysis.ipynb`: with the true gains or with self-calibrated gains the
reconstruction error is 0.132 (limited by the 23.5 % unsampled UV cells); ignoring the gains, 0.142.

---

## Quick start

All commands run from the project root. The environment is the conda env `paperenv` (Python 3.14,
torch 2.14.1 + CUDA 13.0, falcon-sbi 0.5.1, sbi, wandb, numpy, scipy, matplotlib, pyyaml, corner,
pandas, jupyter / nbclient), pinned in `environment.yml`. Earlier runs were trained in an older env
(`newfalcongaincal`: Python 3.12, torch 2.5.1 + CUDA 12.4, falcon-sbi 0.4.1), which cannot run the
current `config.yml`.

```bash
conda env create -f environment.yml && conda activate paperenv


# check everything (~15 s; GPU if available, CUDA_VISIBLE_DEVICES="" forces the CPU)
python -m unittest discover -s tests -v

# figures of every simulator stage, with value checks
python scripts/plot_pipeline.py
python scripts/plot_reference.py                  # the calibrator as the instrument sees it

# train and sample (needs GPUs: config.yml asks ray for 0.9 GPU per estimator)
falcon launch                                     # new run directory under output/
falcon graph                                      # print the graph only

# Fisher forecast (~1 min) -> fisher/fisher_results.npz, then fisher/fisher_analysis.ipynb
python fisher/fisher_forecast.py
```

Notebooks find the project root themselves (the first parent folder holding `config.yml`), so
they run from their own folder or from the root.

### falcon version

`config.yml` was first written for falcon 0.4.1 and moved to the 0.5 format. If you edit it or
compare it with an older run's config, the differences are:

| 0.4.1 | 0.5.x |
|---|---|
| `paths.import: "./src"` | `paths.imports: ["./src"]` (a list) |
| `buffer.store_fraction: 0.01` | removed; `buffer.snapshot_every: 100` writes every 100th sample to disk |
| `_target_: falcon.estimators.Gaussian` | `_target_: falcon.estimators.GaussianFullCov` |
| estimator options grouped under `loop:`, `network:`, `optimizer:`, `inference:` | flat: every key under `estimator:` is a constructor argument of the estimator class |
| `num_epochs` | `max_epochs` |
| `scheduler_patience` | `lr_patience` |
| `use_best_models_during_inference` | `use_best_models` |

The embedding (`_target_` / `_input_`), node keys (`parents`, `evidence`, `observed`, `ray`,
`sample_chunk_size`), priors, logging and the simulator classes in `src/model.py` are unchanged.
falcon 0.5 rejects unknown `paths` and `buffer` keys and unknown estimator arguments with an error.

`falcon launch -o output/<run>` resumes from the `config.yml` saved in that run directory, so a
run made with falcon 0.4.1 cannot be resumed with falcon 0.5. Start a new run.

### Typical workflows

* **Change the set-up** (grid, noise, antennas, calibrator, truth): edit `src/settings.py`; keep
  the priors in `config.yml` consistent (the `z` list has 2 × `len(UNCAL_ANT)` entries, the truth
  must lie inside the priors — the tests check both); run `python scripts/gen_mock_data.py`; run
  the tests; train a new run. A different array, track, integration time, z or grid needs a new
  tracks file (`settings.PADDED_PATH`).
* **Analyse a run**: set `RUN_NAME` (your output folder: a name under `output/` or a path) in the
  first code cell of `notebooks/plot_posteriors.ipynb`, then of `fisher/fisher_analysis.ipynb`. The
  notebooks do not compare the run's config with `config.yml`: pick a run that matches `data/`.
* **Check a run with the tests**: `tests/test_scripts.py` (`TestRun`) checks the latest run under
  `output/` by default and prints which one (`TestRun: using ...`); set `RUN_NAME` at the top of that
  file to check another.
* **Do not regenerate `data/` for an existing run**: a run conditions on the `data/` it was trained
  with.

### Full re-run: data → Fisher → training → analysis

1. **Settings** (`src/settings.py`). With noise on (`NOISE_STD`, `NOISE_UNIT`, `N_DAYS`, see
   [Thermal noise](#thermal-noise)), check `CALIBRATOR_FLUX`: at 1000 h the noise on one V_ref
   baseline is ~200 mK. The 2.7 mK calibrator of run_01–run_11 gave a 0.02 mK signal (Stage 1 would
   learn nothing); the current 2.7 × 10⁵ mK gives ~2 × 10³ mK, so SNR ~10 per baseline (a 1 Jy
   calibrator is ≈ 8.9 × 10⁶ mK). The 21-cm signal is then below the noise power in every k-bin of
   `pk_obs` (see [Thermal noise](#thermal-noise)).
2. **Mock observation, on the CPU** (seeded draws differ between CPU and GPU, so the GPU would give
   another true field), then the tests:
   ```bash
   CUDA_VISIBLE_DEVICES="" python scripts/gen_mock_data.py
   python -m unittest discover -s tests -v
   ```
3. **Fisher forecast** (~1 min; fixed true gains). With noise on, first set
   `FISHER = "both_numeric"` in `fisher/fisher_config.py` (`"both_analytic"` assumes cosmic
   variance only):
   ```bash
   python fisher/fisher_forecast.py              # -> fisher/fisher_results.npz
   ```
4. **Train** on a GPU node. Optionally rename `logging.wandb.group` in `config.yml` first. Training
   on the GPU with CPU-made `data/` is fine (the observation is a fixed file):
   ```bash
   falcon graph                                  # cheap check that every node builds
   falcon launch                                 # -> new output/run_XX
   ```
5. **Analyse**: set `RUN_NAME` to the new run's folder in `notebooks/plot_posteriors.ipynb` and
   `fisher/fisher_analysis.ipynb` and run them; run the tests (`TestRun` takes the latest run, or
   `RUN_NAME` in `tests/test_scripts.py`) and the slow tests (`RUN_SLOW=1 ...`, see [Tests](#tests));
   replace the [earlier results](#results-of-an-earlier-run) and the Status line at the top.

---

## Conventions

* Arrays are `array[..., y, x]` (row = y down, column = x right).
* **Images** have the beam / phase centre at pixel (64, 64), as displayed.
* **UV arrays** are in FFT order: DC at [0, 0], negative frequencies wrapped — the order of the
  tracks file and `fftfreq`. `np.fft.fftshift` is used only for display.
* `func.image_to_uv` = `fft2(ifftshift(·))` and `func.uv_to_image` = `fftshift(ifft2(·))` (both
  orthonormal) are the only image ↔ UV transforms. A source at the beam centre has zero phase on
  every baseline; `uv_to_image(image_to_uv(img)) == img`.
* UV maps are Hermitian (each baseline also gridded as its conjugate at (−u, −v)), so dirty images
  are real; the DC pixel is dropped, so they have zero mean.
* P(k): `PowerSpectrumMeasurer` returns |δ̃_ortho|² dx dy and `DensityField2D` draws modes with
  variance P / (dx dy), so the measured P(k) equals the analytic one.
* Gains are stored interleaved `[Re g_0, Im g_0, Re g_1, …]`; baseline (i, j), i < j, carries
  g_i conj(g_j) in `torch.triu_indices` order (the order of the tracks file and the layout file).

## Thermal noise

Three settings in `src/settings.py`:

| Setting | Meaning |
|---|---|
| `NOISE_STD` | std of the complex noise on ONE visibility: one baseline, one 30 s integration (E\|n\|² = NOISE_STD²; Re and Im each NOISE_STD / √2) |
| `NOISE_UNIT` | `"mK"` (pipeline units, default) or `"Jy"` (physical; converted to mK once in `src/model.py`) |
| `N_DAYS` | days the 4 h track is observed (same UV coverage every sidereal day); `T_OBS_H = 4 h × N_DAYS`, e.g. 250 days = 1000 h |

`src/model.py` turns them into `model.NOISE_STD = NOISE_STD [mK] / √N_DAYS` (one 30 s integration
of the whole observation), and the noise nodes divide further by √n, n = integrations of ONE track:
per baseline for V_ref, per UV pixel for the science maps. The noise is added after the gains
(gain-independent) and is Hermitian like the data: the (j, i) entry of V_ref is the conjugate of (i, j),
the UV pixel at −u the conjugate of +u. The model assumes the same gains on every day.
`ThermalNoiseUV(noise_std=...)` / `ReferenceVisFromGains(noise_std=...)` override the level for one
node (mK; `plot_pipeline.py` uses 0.0).

**Units.** The pipeline works in mK: images are brightness temperatures and visibilities are their
ortho-FFT. `NOISE_UNIT = "mK"` (default) means `NOISE_STD` is already in these units;
`NOISE_UNIT = "Jy"` means it is a physical visibility noise in Jy, which `src/model.py` converts
once to mK before it is added. The conversion is `functionlistnew.jansky_to_mK` / `mK_to_jansky`
(any tensor, array or number; `domain="image"` for Jy per pixel, `"uv"` for Jy per visibility —
they differ by N = 128). It uses the project cosmology (Planck 2018, D_c(9) = 9401 Mpc): 1 Jy per pixel = 8.91 × 10⁶ mK,
1 Jy per visibility = 6.96 × 10⁴ mK.

**Cosmology and the tracks file.** The tracks were made with tools21cm 2.4.3,
`get_full_uv_map_with_antenna_stamp(128, 9, "AA*", 4, 30, 512)`, which grids each baseline at UV cell
`round(u_λ × box / z_to_cdist(z))`, with tools21cm's constants (`const.py`) set to the project's:
Planck 2018, exact c and ν21, so `z_to_cdist(9)` = 9400.70 Mpc = `functionlistnew.comoving_distance(9)`.
Neither that tools21cm copy nor the conversion notebook is kept in this folder; regenerating the tracks
needs tools21cm 2.4.3 with those constants. Recomputing the tracks from `src/skalow_AAstar_layout.txt`
with this recipe reproduced `src/paddedAAstar_4_30_9_128_512.pth` bit for bit (checked 2026-10-14). The
earlier file, made with tools21cm's defaults (h = 0.7, Ω_m = 0.27, c = 3.0 × 10⁵ km/s, ν21 = 1420 MHz,
D_c(9) = 9566.75 Mpc), had every baseline 1.8 % too close to the centre; the [earlier run](#results-of-an-earlier-run) was trained with it.
Other properties of the tracks: hour angle −2 h … +2 h about transit (15°/h), declination −30°
(tools21cm's default), baseline (i, j) = (r_i − r_j) / λ in `itertools.combinations` order
(= `torch.triu_indices`), nearest-cell gridding, negative indices wrapped (FFT order).

It is **on**: `NOISE_UNIT = "Jy"`, `NOISE_STD = 0.9930 · √(227 kHz / DNU_HZ)` with `DNU_HZ = 227 kHz`
(one 4 Mpc slice, the same channel as the simulated sky), i.e. **0.9930 Jy = 6.91 × 10⁴ mK** per 30 s
visibility (Giri et al. 2018 eq. 4, 1 polarisation, SKAO AA* station A/T, 30 s), and `N_DAYS = 250`
(1000 h); `notebooks/noiseclaude.ipynb` section 2b, and `notebooks/noise.ipynb` derives the same value
from the radiometer equation (Planck 2018, as everywhere). With `N_DAYS = 250` the effective value is
**4.37 × 10³ mK** (`model.NOISE_STD`). History: 0 up to run_11; later runs used wider channels,
DNU_HZ = 16 × or 25 × 227 kHz (0.248 / 0.199 Jy; run_19 was trained with 0.199 Jy, the data/ of git
commit 116e6e1, as are the earlier `data_dnu227kHz/` and `data_cal2p7mK/`).

In the mock observation the 21-cm signal is below the noise power in **every** k-bin: in subset 0 the
signal-to-noise power ratio is at most 0.56 (k = 0.017 Mpc⁻¹) and above 0.1 only for k ≲ 0.09 Mpc⁻¹;
subset 1 is at most 0.07. Summed over all bins and both subsets, the signal is detected at
SNR = (S C⁻¹ S)^½ ≈ 1.8 (S = signal band powers, C = band-power covariance with noise, both from
`fisher/fisher_results.npz`). On the calibrator side, one V_ref reference-row baseline (480
integrations) has noise 200 mK against |S_ref| = 2.14 × 10³ mK, SNR ≈ 11.
The 2.7 mK calibrator of run_01–run_11 (≈ 0.3 µJy) is far too faint: a 1 Jy calibrator is
`CALIBRATOR_FLUX` ≈ 8.9 × 10⁶ mK. The calibrator is therefore now 2.7 × 10⁵ mK (≈ 0.03 Jy).

## Devices (CPU / GPU)

Everything picks the GPU if there is one and the CPU otherwise — `src/` (falcon), the scripts,
the Fisher forecast and the notebooks. Results agree between devices to float rounding, with one
exception: torch draws **different random numbers on CPU and GPU for the same seed**. So

* the true field of the mock observation depends on where `scripts/gen_mock_data.py` ran; it
  records this in `data/mock_device.npy` (the current `data/` was made on the CPU, `cpu`). Checks that
  regenerate the truth (`scripts/plot_pipeline.py`, `notebooks/plot_posteriors.ipynb`,
  `notebooks/Antennaedebug.ipynb`, `tests/test_devices.py`) name both devices;
  `plot_posteriors` draws truth-seed fields on the device of `data/`;
* Monte-Carlo results (the Fisher forecast, noise realisations) differ between devices at the
  Monte-Carlo level (~3 % in the Fisher sigmas, measured for an earlier set-up).

`tests/test_devices.py` checks that the simulator reproduces `data/` from the stored truth on
whatever device it runs, and, on a GPU node, that CPU and GPU agree component by component. If the
devices disagree by more than float rounding, it is a bug.

---

## Tests

```bash
python -m unittest discover -s tests -v                                  # default, ~15 s
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v          # force the CPU
RUN_SLOW=1 python -m unittest discover -s tests -p "test_slow.py" -v     # + notebooks, Fisher (~2 min)
```

Nothing in the project is written by the tests (scripts and notebooks run with temporary output).

| File | What it checks |
|---|---|
| `test_pipeline.py` | the simulator: config (targets, parents, priors vs truth), FFT conventions (phase centre, round trip, FFT-ordered tracks), sky model (Hermitian modes, measured P(k) = analytic), UV path (exact sampling with unit gains, Hermitian x, real DC-free dirty images, PSF at the beam centre), noise (Hermitian, std ∝ 1/√n, zero where unobserved and on off baselines), reference path (S_ref flat, V_ref = g S g*, gains recoverable from the reference row), embeddings, and that `data/*.npy` come from the current code |
| `test_devices.py` | the simulator reproduces `data/` from the stored truth on the current device; the seeded truth is reproduced on the device that made `data/`; on a GPU node, CPU and GPU agree for every deterministic component |
| `test_scripts.py` | `gen_mock_data.py` reproduces `data/` exactly; `plot_pipeline.py` passes all its checks; `plot_reference.py` sees the calibrator on every observed baseline; `TestRun`: a training run has its complete posterior samples, inside the priors of the run's own `config.yml`. The run is `RUN_NAME` at the top of the file; `None` (default) = the latest run under `output/`. The run used is printed (`TestRun: using ...`) |
| `test_gain_prior.py` | the gain prior (r ~ normal(0, GAIN_R_STD), θ ~ normal(0, GAIN_TH_STD), g = (1 + r) e^{iθ}) and `src/gain_formats.py`: every past run's z read as gains in its own format (square, polar_warp, r_theta, r_theta_normal) |
| `test_fisher.py` | the Fisher maths on a synthetic case with a known answer (Hartlap debiasing over many small surveys, Percival m1 against a hand-computed value, prior, covariance terms, pseudo-inverse fallback); the knobs vs `config.yml`; the stored bundle is complete, records its knobs, has converged linear and log gradients (d ln P / d log10 A = ln 10) and is reproduced exactly by the shared assembly code |
| `test_slow.py` (opt-in) | every notebook runs top to bottom; `fisher_forecast.py` runs and agrees with the stored bundle to Monte-Carlo precision |

---

## Notes and known limitations

* **Reference-row embedding.** Stage 1 uses only the reference row of V_ref (r in `REF_ANT`), and
  of it only the baselines to the uncalibrated stations: 106 of the 230 reference-row baselines in
  the tracks (the other 124 go to off stations and are 0). With the default layout (uncalibrated
  1–106) every uncalibrated station has such a baseline. If you add uncalibrated stations, check
  this again (with uncalibrated 1–206, stations 201–206 had none and stayed at the prior);
  `VRefUpperTriEmbedding` uses all 5 671 observed baselines between stations that are on.
* **Constant inputs and CPU vs GPU** (history, `output/run_01`, old layout with 200 known
  stations). The 124 first-row baselines to known stations equalled S_ref[0, j] in every
  simulation, and their float32 values differ by ~1e-9 between CPU and GPU. `GaussianFullCov`
  divides each input by its training std, floored at √`min_var`; with `min_var = 1e-20` a constant
  feature was divided by 1e-10. In `run_01` (data made on the CPU, trained on the GPU) that turned
  the rounding difference into a ~50σ input at the observation: the network ignored V_ref there,
  the proposal stayed at z ≈ 0 and the z posterior was uncorrelated with the truth. The embedding
  drops baselines to known stations and `min_var = 1e-6` (std floor 1e-3; the informative features
  have std ≈ 1.2e-2). Still, make `data/` and train on the same kind of device where you can.
* **Unequal UV subsets.** The two subsets split all 46 971 baselines by index (first / second half
  of the `triu` order), not only the observed ones. With stations 107–306 off, subset 0 (first
  station 0–89) holds 5 535 of the 5 671 observed baselines and subset 1 only 136 (among stations
  90–106), so subset 1 has fewer baselines per UV cell.
* **Gain errors only partly average out in the UV maps.** Each UV pixel holds the
  integration-weighted mean of g_i g_j* over the baselines that land in it, so zero-mean errors
  partly cancel — well in the dense centre, poorly at the coverage edge and in subset 1, where few
  baselines contribute and the mean of |g|² exceeds |mean g|². This biases pk_obs relative to
  perfect gains in a scale-dependent way (`notebooks/codetest.ipynb`, section 9, gives the ratio
  per k-bin for the mock observation); the bias is degenerate with the P(k) shape. Stage 2 therefore
  conditions on `pk_cal`, the P(k) after every visibility is corrected with the gain estimate, not on
  the uncalibrated `pk_obs` (run_01–run_08 used `pk_obs` + `V_ref`).
* **2D, single channel.** The sky is one 2D slice (one 227 kHz channel at 4 Mpc depth), and the
  thermal noise is for the same 227 kHz channel; a real power-spectrum measurement averages many
  channels.
* **Fisher forecast with noise.** `fisher_forecast.py` adds the same thermal noise as the SBI
  pipeline; the `both_analytic` covariance derivative assumes cosmic variance only (and is
  identically zero in log space), so use `FISHER = "both_numeric"` when the noise matters.

"""
Shared settings — the ONE place to change the simulation set-up.

Every script reads its numbers from here (src/model.py, scripts/gen_mock_data.py,
scripts/plot_pipeline.py, scripts/plot_reference.py, fisher/fisher_forecast.py),
so the simulator used for training, the mock observation and the Fisher forecast cannot
drift apart. Only the priors live elsewhere (config.yml, read by falcon); the scripts check
the true values below against them.

This module has no heavy imports, so notebooks can use it cheaply:
    import sys; sys.path.insert(0, "../src"); import settings     # from notebooks/
"""

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR     = Path(__file__).resolve().parent
ROOT_DIR    = SRC_DIR.parent
DATA_DIR    = ROOT_DIR / "data"          # observation + truth (*.npy), from scripts/gen_mock_data.py
FIGURES_DIR = ROOT_DIR / "figures"       # figures of scripts/ and notebooks/
CONFIG_PATH = ROOT_DIR / "config.yml"

# ---------------------------------------------------------------------------
# Instrument  —  SKA-Low AA*, 4 h track at 30 s integrations, z = 9, 128 px, 512 Mpc
# ---------------------------------------------------------------------------
# Baseline tracks on the UV grid, (n_baselines, 3, L): [x (col), y (row), t] per track
# sample, in FFT order (DC at [0, 0]); t = number of INT_TIME integrations in that pixel.
# The file name encodes the set-up: AA*, 4 h, 30 s, z = 9, 128 px, 512 Mpc.
PADDED_PATH  = SRC_DIR / "paddedAAstar_4_30_9_128_512.pth"
TOTAL_TIME_H = 4.0      # length of ONE track — fixed by PADDED_PATH (see N_DAYS for repeats)
INT_TIME_S   = 30.0     # documentation only — fixed by PADDED_PATH

N_PIX     = 128         # image / UV grid side [px]
BOX_SIZE  = 512.0       # image side [Mpc]  →  pixel size BOX_SIZE / N_PIX = 4 Mpc
REDSHIFT  = 9.0
N_SUBSETS = 2           # baselines are split into this many UV subsets (one UV map each)

# Cosmology — Planck 2018 (Paper VI, TT,TE,EE+lowE+lensing; flat ΛCDM, Ω_Λ = 1 − Ω_m), used for
# the 21-cm brightness temperature, the comoving distance (mK <-> Jy) and notebooks/noise.ipynb.
HUBBLE_H = 0.674        # H0 / (100 km/s/Mpc)
OMEGA_M  = 0.315        # matter density
OMEGA_B  = 0.0492       # baryon density (Ω_b h² = 0.02237)
HELIUM_Y = 0.2454       # primordial helium mass fraction Y_p
# The tracks (PADDED_PATH) were made with tools21cm 2.4.3 with its constants set to these same values
# (not shipped here; see README "Cosmology and the tracks file"): they are gridded with
# D_c(9) = 9400.70 Mpc, as functionlistnew.comoving_distance gives.

# Antenna layout: indices of each antenna type. Together they must cover 0 .. n_ant-1 exactly once.
#   reference     g = 1 + 0j
#   known         g = 1 + 0j
#   uncalibrated  g = (1 + r) e^{iθ}, one (r, θ) pair of z per antenna (UNCAL_ANT order;
#                 functionlistnew.z_to_gains) → z has 2 * len(UNCAL_ANT) parameters
#   off           g = 0        (switched off: their baselines carry no signal and no integrations)
# Default for AA* (307 antennas): reference 0, uncalibrated 1-106, off 107-306, none known → 212.
# Changing the layout: the z prior list in config.yml must have 2 * len(UNCAL_ANT) entries
# (checked by scripts/gen_mock_data.py and the tests).
REF_ANT   = np.array([0])
KNOWN_ANT = np.array([], dtype=int)
UNCAL_ANT = np.arange(1, 107)
OFF_ANT   = np.arange(107, 307)
# Antennas that are on (reference, known, uncalibrated), sorted by antenna index. V_ref is stored on
# these only: V_ref[a, b] = full matrix [ON_ANT[a], ON_ANT[b]] (antenna order and i < j kept; the off
# rows / columns are always 0 and dropped). functionlistnew.on_positions maps antenna index → position.
ON_ANT    = np.sort(np.concatenate([REF_ANT, KNOWN_ANT, UNCAL_ANT]).astype(int))

# Gain prior of the uncalibrated antennas: g = (1 + r) e^{iθ}, z interleaved (r_0, θ_0, r_1, θ_1, ...)
# with r ~ normal(0, GAIN_R_STD) and θ ~ normal(0, GAIN_TH_STD) (falcon priors in config.yml).
# The true z is one draw from this prior (seed TRUE_Z_SEED; up to now 0.9 × that draw).
# GAIN_R_STD = 0.15: 1 + r < 0 is a 6.7σ event (never happens in practice).
# GAIN_TH_STD = 0.5 rad (29°; run_01-run_10 and now): |θ| > π is a 6.3σ event (~3e-10 per phase),
# so θ and θ - 2π (the same data) practically never meet. run_11 used 1.0 rad (3.1σ: ~16 % of prior
# draws had one of the 106 phases beyond ±π). The true phases reach max |θ| = 1.36 rad. run_08 used
# θ ~ uniform(-π, π): falcon's Gaussian estimator could not represent the posterior wrapping around
# at ±π and never learned the phases.
GAIN_R_STD    = 0.15
GAIN_TH_STD   = 0.5

# ---------------------------------------------------------------------------
# Thermal noise
# ---------------------------------------------------------------------------
# Std of the complex noise on ONE visibility (one baseline, one INT_TIME integration),
# E|n|^2 = NOISE_STD^2. Averaging n integrations keeps the signal and gives NOISE_STD / sqrt(n)
# (V_ref: n per baseline; UV maps: n per pixel).
# NOISE_UNIT "mK": already in the pipeline's visibility units (the ortho-FFT of the sky in mK).
#            "Jy": a physical visibility noise (e.g. from the radiometer equation); src/model.py
#                  converts it once with functionlistnew.jansky_to_mK(..., "uv") and the
#                  simulator adds it in mK, like everything else.
# Value: Giri et al. 2018 eq. 4 with 1 polarisation (no eta_S), sigma_c = SEFD / sqrt(dnu dtau), the SKAO
# AA* station A_eff/T_sys = 1.066 m^2/K at 142.04 MHz (SKAO-TEL-0000818 Rev 02 Table 5, SEFD = 2591 Jy),
# dnu = 227.0 kHz (one 4 Mpc slice, Giri eq. 3), dtau = 30 s: 0.9930 Jy = 6.913e4 mK complex std
# (Re, Im 0.7022 Jy each). With dnu = 10 MHz it would be 0.1496 Jy. notebooks/noiseclaude.ipynb section 2b.
# The noise channel DNU_HZ is one 227 kHz slice, the same 4 Mpc slice as the simulated sky, so signal and
# noise refer to the same channel. sigma ∝ 1/sqrt(dnu): a wider channel, DNU_HZ = m x DNU_SLICE_HZ, divides
# the noise by sqrt(m) (16 x: 0.24825 Jy; 25 x: 0.1986 Jy, the data/ of run_19), but the sky would still be
# one 4 Mpc slice, which overstates the 21-cm fluctuations of a wider channel (optimistic signal-to-noise).
DNU_SLICE_HZ = 227.0e3                 # one 4 Mpc slice: the dnu the 0.9930 Jy above was computed for
DNU_HZ       = 1 * DNU_SLICE_HZ       # channel width of the noise: 227 kHz (one 4 Mpc slice)
NOISE_STD    = 0.9930 * (DNU_SLICE_HZ / DNU_HZ) ** 0.5   # [Jy] = 0.9930
NOISE_UNIT   = "Jy"
# Observing time: the 4 h track (PADDED_PATH) is observed on N_DAYS days with the same UV coverage
# (it repeats every sidereal day), so every baseline / UV pixel has N_DAYS times the integrations
# and src/model.py divides the noise by sqrt(N_DAYS). The signal and the gains are the same every day.
#   e.g. N_DAYS = 250  →  T_OBS_H = 1000 h  →  noise / sqrt(250)
N_DAYS  = 250                        # 1000 h
T_OBS_H = N_DAYS * TOTAL_TIME_H      # total observing time [h] (derived)

# ---------------------------------------------------------------------------
# Skies
# ---------------------------------------------------------------------------
# Reference calibrator (Stage 1): a Gaussian of CALIBRATOR_SIGMA px and peak CALIBRATOR_FLUX
# at the beam / phase centre, pixel (N_PIX // 2, N_PIX // 2). Narrow and on the phase centre
# → the same S_ref ≈ CALIBRATOR_FLUX / N_PIX on every observed baseline.
# 2.7e5 mK (≈ 0.03 Jy; 1 Jy ≈ 8.9e6 mK): |S_ref| ≈ 2.14e3 mK per observed baseline.
# run_01-run_11 used 2.7 mK (|S_ref| ≈ 0.0214 mK; their data/ is data_cal2p7mK/ in git commit 116e6e1, deleted from the working tree).
CALIBRATOR_FLUX  = 2.7e5   # [mK]
CALIBRATOR_SIGMA = 0.3   # [px]

# Science sky (Stage 2): 21-cm brightness temperature + this times the calibrator-shaped
# Gaussian (a bright source at the beam centre). 0 = no foreground in the science field.
SCIENCE_FOREGROUND_FLUX = 0.0   # [mK]

# ---------------------------------------------------------------------------
# Truth for the mock observation (scripts/gen_mock_data.py and the Fisher forecast)
# ---------------------------------------------------------------------------
TRUE_Z_SEED  = 99       # true z: a prior draw → true gains z_to_gains(true_z)
# Broken power law [log10(A), n1, n2, log10(k_break)]:
#   P(k) = A (k / k_break)^n1  (k <= k_break),  A (k / k_break)^n2  (k > k_break)
# k_break = 0.10 Mpc^-1. With the default antenna layout (antennas 0-106 on) the k-bins with
# data span k ≈ 0.013-0.33 Mpc^-1 in both UV subsets (29 bins each): the break leaves ~1 decade
# below it (~100 sampled modes per subset) and ~0.5 decade above (~900 modes). This truth gives
# a pixel rms σ_δ = 0.21, σ_T = 5.7 mK (δ < -1 in ~1e-6 of pixels) for a z ≈ 9 slice at 4 Mpc.
TRUE_PW         = (1.0, -0.5, -2.0, -1.0)
TRUE_FIELD_SEED = 54    # seed of the true density-field realisation
OBS_NOISE_SEED  = 77    # seed of the mock observation's per-visibility thermal noise (model.observe_per_frame;
                        # CPU generator, so the same numbers on CPU and GPU)
PW_NAMES        = ("log10_A", "n1", "n2", "log10_k_break")


def sample_z_prior(n_uncal_ant: int, n: int = 1, generator=None):
    """
    n draws (n, 2 * n_uncal_ant) float32 from the z prior of config.yml: interleaved
    (r_k, θ_k) with r ~ normal(0, GAIN_R_STD), θ ~ normal(0, GAIN_TH_STD). `generator` is an optional
    torch.Generator (the global torch RNG otherwise).
    """
    import torch
    r = GAIN_R_STD * torch.randn(n, n_uncal_ant, generator=generator)
    th = GAIN_TH_STD * torch.randn(n, n_uncal_ant, generator=generator)
    return torch.stack([r, th], dim=-1).reshape(n, 2 * n_uncal_ant)


def true_z(n_uncal_ant: int):
    """
    True z (1, 2 * n_uncal_ant), float32 tensor on the CPU: one draw from the prior
    (sample_z_prior), not shrunk; test_gain_prior checks 1 + r > 0 and -π < θ < π.
    The true gains are functionlistnew.z_to_gains(true_z) = (1 + r) e^{iθ}.

    Drawn from a private generator (seed TRUE_Z_SEED), so the global torch RNG is left untouched.
    The draw depends on its length: changing the antenna layout gives different true gains for every
    antenna, not a truncation of the previous ones.
    """
    import torch
    gen = torch.Generator().manual_seed(TRUE_Z_SEED)
    return sample_z_prior(n_uncal_ant, 1, generator=gen)


def check_truth_inside_priors(z_values) -> None:
    """
    Assert that TRUE_PW and the true z lie inside the priors of config.yml.

    'uniform' priors: lo <= value <= hi. 'normal' priors are unbounded: the value must only be
    finite. The z priors must alternate ['normal', 0, GAIN_R_STD] (r) and ['normal', 0, GAIN_TH_STD] (θ),
    as functionlistnew.z_to_gains and sample_z_prior assume.
    """
    import math
    import yaml
    graph = yaml.safe_load(CONFIG_PATH.read_text())["graph"]
    for node, values in (("pw", list(TRUE_PW)), ("z", list(z_values))):
        priors = graph[node]["simulator"]["priors"]
        assert len(priors) == len(values), \
            f"{node}: config.yml has {len(priors)} priors, the true value has {len(values)}"
        for k, ((kind, *par), v) in enumerate(zip(priors, values)):
            if kind == "uniform":
                lo, hi = par
                assert lo <= v <= hi, f"true {node}[{k}] = {v:.4f} outside config.yml prior [{lo}, {hi}]"
            elif kind == "normal":
                assert math.isfinite(v), f"true {node}[{k}] = {v} is not finite"
            else:
                raise AssertionError(f"{node}[{k}]: unsupported prior {kind!r} in config.yml")
    zp = graph["z"]["simulator"]["priors"]
    ok_r = all(p[0] == "normal" and float(p[1]) == 0.0 and math.isclose(float(p[2]), GAIN_R_STD)
               for p in zp[0::2])
    ok_t = all(p[0] == "normal" and float(p[1]) == 0.0 and math.isclose(float(p[2]), GAIN_TH_STD)
               for p in zp[1::2])
    assert ok_r and ok_t, ("z priors must alternate ['normal', 0.0, GAIN_R_STD] (r) and "
                           "['normal', 0.0, GAIN_TH_STD] (θ): functionlistnew.z_to_gains assumes (r, θ) pairs")

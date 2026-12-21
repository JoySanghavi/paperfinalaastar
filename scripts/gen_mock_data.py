"""
Generate the mock observation (and truth) that falcon conditions on.

The observation is produced by the SAME simulator nodes falcon trains on (src/model.py),
with the truth from src/settings.py, so the mock data and the training simulations cannot
drift apart. The science observation is made explicitly, one 30 s frame at a time
(model.observe_per_frame): every visibility of every frame gets its own noise draw, x_obs is the
per-pixel mean of the visibilities and x_cal_obs the per-pixel mean of the visibilities each
corrected by the true gains 1/(g_a g_b*) — what an observer does, and what the x / x_cal nodes
reproduce statistically. Re-run this whenever src/settings.py changes.

Writes to data/:
  Observed by falcon (config.yml `observed:`)
    pk_cal_obs.npy        (2, n_bins)      P(k) of the calibrated image per subset  [Stage 2]
                                           (every visibility corrected with the exact true gains)
    V_ref_obs.npy         (N_ON, N_ON) complex  reference visibilities G S_ref G† + N  [Stage 1],
                                           on the antennas that are on: rows / columns ON_ANT.npy
  Intermediate products (analysis / notebooks)
    pk_obs.npy            (2, n_bins)        P(k) of the dirty image per UV subset (diagnostic)
    x_cal_obs.npy         (2, H, W) complex  the same visibilities as x_obs, each corrected with the true
                                             gains before gridding (signal = sampled true sky)
    obsx_cal_obs.npy      (2, H, W) real     corrected images [mK]
  The image chain, step by step (noise is gain-independent: it is added after the gains):
    image.npy             (H, W)             1. true science sky [mK]
    x_nf_obs.npy          (2, H, W) complex  2. visibilities through the true gains and the UV sampling,
                                                normalised per UV pixel, noise-free (per frame, = the
                                                NormalisedUV node to float32 rounding)
    obsx_nf_obs.npy       (2, H, W) real     3. noise-free uncalibrated dirty image = iFFT of 2 [mK]
    noise_uv_obs.npy      (2, H, W) complex  4. noise per UV pixel = x_obs − x_nf_obs: mean of the per-frame
                                                noise draws, std NOISE_STD / sqrt(n) (NOISE_STD includes N_DAYS)
    noise_image_obs.npy   (2, H, W) real     5. noise image = iFFT of 4 [mK]
    x_obs.npy             (2, H, W) complex  2 + 4: normalised UV maps incl. noise
    obsx_obs.npy          (2, H, W) real     6. noisy uncalibrated dirty image = iFFT(2 + 4) = 3 + 5 [mK]
  P(k) along that chain [mK^2 Mpc^2], same estimator (model.pk_measurer); k = true_k.npy
    pk_analytic.npy       (n_bins,)          T0^2 P_delta(k; TRUE_PW), averaged over each bin's k-modes
    pk_image_obs.npy      (n_bins,)          true image (1)
    pk_obs_nf.npy         (2, n_bins)        noise-free uncalibrated dirty image (3)
    pk_noise_obs.npy      (2, n_bins)        noise image only (5)
    (pk_obs.npy: noisy uncalibrated dirty image (6);  pk_cal_obs.npy: corrected image)
    S_ref.npy             (N, N) complex     reference sky matrix (identical to model.S_REF)
    ON_ANT.npy            (N_ON,) int        antenna index of each V_ref_obs row / column (settings.ON_ANT)
    S_obs.npy             (N, N) complex     science sky matrix
    V_dense_obs.npy       (N, N) complex     science visibilities G S G† (noise-free)
  Truth
    true_z.npy            (1, 2 N_uncal)     gain perturbations
    true_pw.npy           (1, 4)             [log10(A), n1, n2, log10(k_break)]
    true_delta.npy        (1, H, W)          density contrast
    true_k.npy            (n_bins,)          k-bin centres [Mpc^-1]
    true_pk_measured.npy  (n_bins,)          measured P(k) of true_delta
  Provenance
    mock_device.npy       ()  str            device the truth was drawn on: "cpu" or "cuda"
  Frozen input normalisation of the embeddings (src/embedding.py), from N_NORM prior-predictive
  simulations (pw and z from the config.yml priors, full chain as falcon; own seed NORM_SEED,
  drawn after the observation, which is therefore unchanged)
    vref_norm.npz         mu, sd (2 N_uncal,)  of VRefAmpPhaseEmbedding's [|v_j|, arg v_j]  [Stage 1]
    pk_cal_norm.npz       mu, sd (2, n_bins)   of log10 pk_cal, NaN on bins without data   [Stage 2]

Runs on the GPU if there is one, else on the CPU (model.device). torch draws different random
numbers on CPU and GPU for the same seed, so the true field (TRUE_FIELD_SEED) depends on the
device: it is recorded in mock_device.npy, and the checks that regenerate the truth
(scripts/plot_pipeline.py, the notebooks) compare against data/ on that device. A falcon run
conditions on the data/ it was trained with — do not regenerate data/ for an existing run.

Run from the project root:
    python scripts/gen_mock_data.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent                # project root
sys.path.insert(0, str(ROOT / "src"))
import functionlistnew as func                               # noqa: E402
import model                                                 # noqa: E402
import settings                                              # noqa: E402


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


# ---------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------
true_z  = settings.true_z(model.N_UNCAL)                       # (1, 2 N_UNCAL) CPU tensor
true_pw = np.array([settings.TRUE_PW])                           # (1, 4)
settings.check_truth_inside_priors(true_z[0].tolist())

print(f"Padded tensor : {tuple(model.padded.shape)}  (nant = {model.NANT}, "
      f"reference = {len(settings.REF_ANT)}, uncalibrated = {model.N_UNCAL}, "
      f"known = {len(settings.KNOWN_ANT)}, off = {len(settings.OFF_ANT)})")
print(f"Grid          : {settings.N_PIX} px, {settings.BOX_SIZE} Mpc;  NOISE_STD = {settings.NOISE_STD};  "
      f"device = {model.device}")

# ---------------------------------------------------------------------------
# Forward model — the falcon graph of config.yml, node by node (batch of 1)
# ---------------------------------------------------------------------------
gains = model.GainsFromZ().simulate_batch(1, to_numpy(true_z))

# df: the DensityFromPw node with a fixed seed for the true realisation
pw    = torch.tensor(true_pw, dtype=torch.float32, device=model.device)        # (1, 4)
delta = to_numpy(model.density_sim.sample_field(*func.pw_to_params(pw),
                                                seed=settings.TRUE_FIELD_SEED))   # (1, H, W)

bt         = model.BrightnessFromDensity().simulate_batch(1, delta)
image      = model.SkyImageFromBrightness().simulate_batch(1, bt)
uvimage    = model.UVSkyFromImage().simulate_batch(1, image)
stacked_uv = model.UVTracksFromGains().simulate_batch(1, gains)
tracked_uv = model.TrackedUVFromSky().simulate_batch(1, uvimage, stacked_uv)
normed_uv  = model.NormalisedUV().simulate_batch(1, tracked_uv)              # closed form, noise-free
# Science observation, explicitly per 30 s frame: V = g_a g_b* Ĩ(u_f) + n for every on-baseline and
# frame, n drawn per visibility (own generator, OBS_NOISE_SEED); x_obs = Σ V / n(u) and
# x_cal_obs = Σ V / (g_a g_b*) / n(u) with the exact true gains, from the SAME visibilities.
# The global RNG is advanced exactly as the former ThermalNoiseUV draw did, so V_ref_obs (drawn next
# from the global RNG) is unchanged.
_ = torch.randn((1, *model.UV_NOISE_SCALE.shape[1:]), device=model.device)
x_obs, x_cal_obs, x_nf, counts_pf = model.observe_per_frame(
    uvimage, gains, g_hat=gains, generator=torch.Generator().manual_seed(settings.OBS_NOISE_SEED))
assert np.array_equal(counts_pf, to_numpy(model.UV_COUNT)), "per-frame integrations != UV_COUNT"
_err = np.abs(x_nf - normed_uv).max() / np.abs(normed_uv).max()
assert _err < 1e-5, f"per-frame noise-free x != NormalisedUV node (relative {_err:.1e})"
normed_uv  = x_nf                                                           # consistent with x_obs
noiseimage = x_obs - x_nf                                                   # the noise in x_obs
obsx_obs   = model.DirtyImageFromUV().simulate_batch(1, x_obs)
obsx_nf    = model.DirtyImageFromUV().simulate_batch(1, normed_uv)       # noise-free dirty image
noise_img  = model.DirtyImageFromUV().simulate_batch(1, noiseimage)      # noise image
# the inverse FFT is linear: noisy dirty image = noise-free dirty image + noise image
_err = np.abs(obsx_obs - (obsx_nf + noise_img)).max() / max(np.abs(obsx_obs).max(), 1e-30)
assert _err < 1e-5, f"obsx_obs != obsx_nf + noise_image (relative {_err:.1e})"
pk_obs     = model.PkFromDirtyImage().simulate_batch(1, obsx_obs)
V_ref      = model.ReferenceVisFromGains().simulate_batch(1, gains)
# Calibrated ("corrected") observation: x_cal_obs from above, every visibility corrected with the
# EXACT true gains, so the gain effect cancels perfectly (training sims use the batch estimate ĝ)
obsx_cal_obs = model.DirtyImageFromUV().simulate_batch(1, x_cal_obs)
pk_cal_obs   = model.PkFromDirtyImage().simulate_batch(1, obsx_cal_obs)

# Dense science path (auxiliary, noise-free)
S_obs   = model.SkyMatrixFromUVSky().simulate_batch(1, uvimage)
V_dense = model.DenseVisFromGains().simulate_batch(1, gains, S_obs)

# Measured P(k) of the true density field
k_centers, pk_true, _ = model.pk_measurer(torch.tensor(delta, device=model.device))

# P(k) along the image chain [mK^2 Mpc^2]
pk_image = to_numpy(model.pk_measurer(torch.tensor(image, device=model.device))[1])        # (1, n_bins)
pk_obs_nf = model.PkFromDirtyImage().simulate_batch(1, obsx_nf)                            # (1, S, n_bins)
pk_noise  = model.PkFromDirtyImage().simulate_batch(1, noise_img)
# analytic: T0^2 P_delta(k), averaged over the k-modes of each bin exactly as pk_measurer bins them
_m   = model.pk_measurer
_k   = func.make_kgrid((settings.N_PIX, settings.N_PIX), settings.BOX_SIZE, model.device, rfft=True)
_p   = func.power_spectrum_2d(_k, *func.pw_to_params(pw))[0].reshape(-1) * _m.valid_f.to(_k.device)
_sum = torch.zeros(_m.n_bins, device=_k.device, dtype=_p.dtype).scatter_add_(0, _m.bin_idx_clamped.to(_k.device), _p)
pk_analytic = to_numpy(model.brightness.T0 ** 2 * _sum / _m.safe_counts[0].to(_k.device))
pk_analytic[to_numpy(_m.empty)] = np.nan

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
outputs = {
    # observed by falcon
    "pk_cal_obs":       pk_cal_obs[0],
    "V_ref_obs":        V_ref[0],
    # intermediate products
    "pk_obs":           pk_obs[0],
    "x_cal_obs":        x_cal_obs[0],
    "obsx_cal_obs":     obsx_cal_obs[0],
    "x_obs":            x_obs[0],
    "obsx_obs":         obsx_obs[0],
    "image":            image[0],
    "x_nf_obs":         normed_uv[0],
    "obsx_nf_obs":      obsx_nf[0],
    "noise_uv_obs":     noiseimage[0],
    "noise_image_obs":  noise_img[0],
    "pk_analytic":      pk_analytic,
    "pk_image_obs":     pk_image[0],
    "pk_obs_nf":        pk_obs_nf[0],
    "pk_noise_obs":     pk_noise[0],
    "S_ref":            to_numpy(model.S_REF),
    "ON_ANT":           np.asarray(settings.ON_ANT),
    "S_obs":            S_obs[0],
    "V_dense_obs":      V_dense[0],
    # truth
    "true_z":           to_numpy(true_z),
    "true_pw":          true_pw,
    "true_delta":       delta,
    "true_k":           to_numpy(k_centers),
    "true_pk_measured": to_numpy(pk_true[0]),
    # provenance: seeded draws differ between CPU and GPU
    "mock_device":      np.array(torch.device(model.device).type),
}
for name, arr in outputs.items():
    np.save(settings.DATA_DIR / f"{name}.npy", arr)
    print(f"Saved {name + '.npy':22s} shape {tuple(arr.shape)}  {arr.dtype}")

print(f"\nTrue pw : {dict(zip(settings.PW_NAMES, settings.TRUE_PW))}")

# Noise summary: per visibility (one 30 s integration), per UV pixel after N_DAYS, and the images [mK]
mk_per_jy = func.mK_per_jansky("uv", model.config)
counts    = to_numpy(model.UV_COUNT[0])                                  # (S, H, W) integrations per pixel (4 h)
print(f"\nNoise: NOISE_STD = {settings.NOISE_STD:g} {settings.NOISE_UNIT} per visibility per "
      f"{settings.INT_TIME_S:g} s = {model.NOISE_STD_30S:.4e} mK ({model.NOISE_STD_30S / mk_per_jy:.4g} Jy);  "
      f"N_DAYS = {settings.N_DAYS:g} ({settings.T_OBS_H:g} h)")
for s in range(counts.shape[0]):
    n  = counts[s][counts[s] > 0]
    sp = model.NOISE_STD / np.sqrt(n)
    print(f"  subset {s}: per UV pixel median {np.median(sp):.4g} mK ({np.median(sp) / mk_per_jy:.3g} Jy), "
          f"range {sp.min():.4g}..{sp.max():.4g} mK;  image rms [mK]: true {image[0].std():.4g}, "
          f"noise-free dirty {obsx_nf[0, s].std():.4g}, noise {noise_img[0, s].std():.4g}, "
          f"noisy dirty {obsx_obs[0, s].std():.4g}")

# P(k) table [mK^2 Mpc^2]: every 5th k-bin with data; round-off-only bins (no sampled UV mode) -> NaN
_drop = lambda p: func.drop_roundoff_bins(torch.as_tensor(np.asarray(p, dtype=np.float64))).numpy()
_kk = to_numpy(k_centers)
for s in range(pk_obs.shape[1]):
    cols = {"analytic": pk_analytic, "image": pk_image[0], "dirty nf": _drop(pk_obs_nf[0, s]),
            "dirty+noise": _drop(pk_obs[0, s]), "noise": _drop(pk_noise[0, s]), "pk_cal": _drop(pk_cal_obs[0, s])}
    print(f"\nP(k) subset {s} [mK^2 Mpc^2]\n{'k':>7} " + " ".join(f"{c:>11}" for c in cols))
    for i in np.flatnonzero(np.isfinite(cols["dirty nf"]))[::5]:
        print(f"{_kk[i]:7.3f} " + " ".join(f"{v[i]:11.3e}" for v in cols.values()))

# ---------------------------------------------------------------------------
# Frozen input normalisation of the embeddings (prior-predictive simulations)
# ---------------------------------------------------------------------------
# Same nodes as the falcon graph, in chunks of NORM_CHUNK (CalibratedUV: batch gain estimate of the
# chunk, as in the initial buffer). Drawn after the observation with its own seed.
import warnings                                              # noqa: E402
import yaml                                                  # noqa: E402
import embedding                                             # noqa: E402

N_NORM, NORM_CHUNK, NORM_SEED = 128, 128, 1234
torch.manual_seed(NORM_SEED)                                 # density field + noise draws
gen = torch.Generator().manual_seed(NORM_SEED)               # pw and z prior draws
pw_priors = yaml.safe_load(settings.CONFIG_PATH.read_text())["graph"]["pw"]["simulator"]["priors"]
assert all(p[0] == "uniform" for p in pw_priors), "pw priors must be uniform"
pw_lo = torch.tensor([p[1] for p in pw_priors], dtype=torch.float32)
pw_hi = torch.tensor([p[2] for p in pw_priors], dtype=torch.float32)
vref_row = embedding.VRefRow(uncal_only=True)                # the stage-1 embedding's row selection

feats_vref, logpk = [], []
for start in range(0, N_NORM, NORM_CHUNK):
    B  = min(NORM_CHUNK, N_NORM - start)
    pw_b = to_numpy(pw_lo + (pw_hi - pw_lo) * torch.rand(B, len(pw_priors), generator=gen))
    z_b  = to_numpy(settings.sample_z_prior(model.N_UNCAL, B, generator=gen))
    g_b  = model.GainsFromZ().simulate_batch(B, z_b)
    # Stage 1: V_ref → [|v|, arg v] exactly as VRefAmpPhaseEmbedding before its normalisation
    V_b  = model.ReferenceVisFromGains().simulate_batch(B, g_b)
    feats_vref.append(to_numpy(embedding.VRefAmpPhaseEmbedding.raw_features(vref_row(V_b))))
    # Stage 2: the science chain to pk_cal
    img_b = model.SkyImageFromBrightness().simulate_batch(B, model.BrightnessFromDensity().simulate_batch(
        B, model.DensityFromPw().simulate_batch(B, pw_b)))
    uv_b  = model.UVSkyFromImage().simulate_batch(B, img_b)
    st_b  = model.UVTracksFromGains().simulate_batch(B, g_b)
    trk_b = model.TrackedUVFromSky().simulate_batch(B, uv_b, st_b)
    x_b   = model.VisibilitiesWithNoise().simulate_batch(
        B, model.NormalisedUV().simulate_batch(B, trk_b), model.ThermalNoiseUV().simulate_batch(B, uv_b))
    xc_b  = model.CalibratedUV().simulate_batch(B, x_b, uv_b, st_b, g_b)
    pk_b  = model.PkFromDirtyImage().simulate_batch(B, model.DirtyImageFromUV().simulate_batch(B, xc_b))
    # as PkVRefEmbedding.encode: round-off-only / empty bins dropped (NaN here), log10 of the rest
    pk_b  = func.drop_roundoff_bins(torch.as_tensor(np.nan_to_num(pk_b.astype(np.float32), nan=0.0)),
                                    1e-11, fill=float("nan"))
    logpk.append(to_numpy(torch.log10(pk_b)).astype(np.float64))
    print(f"  normalisation sims {start + B}/{N_NORM}", end="\r")

print()
feats_vref = np.concatenate(feats_vref)                      # (N_NORM, 2 N_uncal)
logpk      = np.concatenate(logpk)                           # (N_NORM, S, n_bins), NaN without data
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN bins → NaN, expected
    pk_mu, pk_sd = np.nanmean(logpk, axis=0), np.nanstd(logpk, axis=0, ddof=1)
# a bin either has data in every simulation or in none (fixed uv coverage)
_has = np.isfinite(logpk)
assert (_has.all(axis=0) | ~_has.any(axis=0)).all(), "k-bins with data in only some simulations"
norm = {
    "vref_norm":   dict(mu=feats_vref.mean(0), sd=feats_vref.std(0, ddof=1)),
    "pk_cal_norm": dict(mu=pk_mu, sd=pk_sd),
}
for name, d in norm.items():
    np.savez(settings.DATA_DIR / f"{name}.npz", **d, n_sims=N_NORM, seed=NORM_SEED)
    ok = np.isfinite(d["mu"])
    print(f"Saved {name + '.npz':22s} mu, sd {d['mu'].shape}: {ok.sum()} features with data, "
          f"sd {np.nanmin(d['sd']):.3g}..{np.nanmax(d['sd']):.3g}")
print("Done. Mock data saved to data/")

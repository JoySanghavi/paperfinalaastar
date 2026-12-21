"""
One mock observation → dirty images with the TRUE gains (uncalibrated) and with UNIT gains
(calibrated), and the corrected image (true-gain data calibrated with slightly wrong gains, as in
the training simulations of stage 2), written to data/test/. Nothing in data/*.npy is touched.

Same truth (src/settings.py) and same simulator nodes (src/model.py) as scripts/gen_mock_data.py:
the true science sky is observed along the AA* baseline tracks with the antenna layout of
settings.py (reference 0 g = 1, uncalibrated 1-106 g = (1 + r) e^{iθ} = func.z_to_gains(z), off 107-306 g = 0).
Both branches get the same thermal-noise realisation (NOISE_STD from settings.py; 0 → noise-free),
so the two dirty images differ only in the gains.

Baselines are stored in triu order and split into two contiguous halves, so subset 0 holds every
on-baseline (i, j) with i <= 89 (all reference baselines 0-j), subset 1 only baselines with both
antennas in 90-106. A few baselines per subset (HL_SUBSET0 / HL_SUBSET1) are drawn on the UV
panels with their true gain product g_i g_j*, and the antennas' gains are listed in a table.

Writes to data/test/:
  image.npy               (H, W)          true science sky [mK]
  true_delta.npy          (1, H, W)       density contrast
  true_z.npy              (1, 2 N_UNCAL)  gain parameters z = (r, θ) per antenna (gains = func.z_to_gains(z))
  gains.npy               (NANT,) complex true complex gain per antenna
  uv_count.npy            (2, H, W)       30 s integrations per UV pixel per subset (the tracks, FFT order)
  x_uncal.npy             (2, H, W) cplx  normalised UV maps, true gains (+ noise)
  x_cal.npy               (2, H, W) cplx  normalised UV maps, unit gains (+ same noise)
  dirty_uncal.npy         (2, H, W)       dirty UNCALIBRATED image per subset [mK]
  dirty_cal.npy           (2, H, W)       dirty CALIBRATED image per subset [mK]
  pk_uncal.npy            (2, n_bins)     P(k) of dirty_uncal                  [mK² Mpc²]
  pk_cal.npy              (2, n_bins)     P(k) of dirty_cal                    [mK² Mpc²]
  dirty_corr.npy          (2, H, W)       CORRECTED image: x_uncal calibrated (model.CalibratedUV, as the
                                          x_cal node: every visibility corrected, then gridded) with
                                          ĝ = gains A × a typical stage-1 error
                                          (CORR_ERR); what a training simulation looks like
  pk_corr.npy             (2, n_bins)     P(k) of dirty_corr                   [mK² Mpc²]
  true_z_B, gains_B, dirty_uncal_B, pk_uncal_B .npy   the same for gain set B: another draw of z from the prior
  pk_true.npy             (n_bins,)       P(k) of the true sky image (all modes)
  pk_analytic.npy         (n_bins,)       T0² P_δ(k), the broken power law of TRUE_PW
  k.npy                   (n_bins,)       k-bin centres [Mpc^-1]
  highlight_baselines.npy (n, 3)          [i, j, subset] of the baselines drawn
  dirty_images.png                        overview figure (gain sets A and B)
  dirty_images_gauss.png                  the same with a Gaussian blob as the true sky

Run from the project root:
    python scripts/gen_test_dirty_images.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import functionlistnew as func                               # noqa: E402
import model                                                 # noqa: E402
import settings                                              # noqa: E402

OUT = settings.DATA_DIR / "test"
OUT.mkdir(parents=True, exist_ok=True)

# Second figure (dirty_images_gauss.png): a Gaussian blob at the beam centre as the true image
GAUSS_PEAK     = 10.0    # [mK]
GAUSS_SIGMA_PX = 10.0    # [px] = 40 Mpc: broad, its UV extent N/(2πσ) ≈ 2 px (shortest baselines only)

# Second set of true gains (B): another draw from the config.yml prior (settings.sample_z_prior:
# r ~ normal(0, GAIN_R_STD), θ ~ normal(0, GAIN_TH_STD), g = (1 + r) e^{iθ}, func.z_to_gains), like set A
# (the settings.py truth: a prior draw with seed TRUE_Z_SEED).
TRUE_Z_SEED_B  = 8

# Corrected image: calibrate the gains-A observation with ĝ = gains A perturbed by a typical
# stage-1 posterior error (σ of r, σ of θ [deg]), drawn with CORR_SEED. Calibrating with the exact
# gains instead cancels them (checked below) and gives the unit-gain image.
CORR_ERR  = (0.03, 3.0)
CORR_SEED = 11

# Baselines drawn on the UV panels (must lie in that subset, both antennas on)
# Chosen for long tracks (11-19 px) and no shared antennas, so each antenna maps to one coloured track.
HL_SUBSET0 = [(0, 53), (0, 68), (0, 73)]           # reference baselines: g0 gj* = gj*
HL_SUBSET1 = [(92, 99), (97, 106), (93, 96)]       # subset 1 has only antennas 90-106


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


# ---------------------------------------------------------------------------
# Truth — identical to scripts/gen_mock_data.py
# ---------------------------------------------------------------------------
true_z  = settings.true_z(model.N_UNCAL)                                     # (1, 2 N_UNCAL)  set A
true_z_B = settings.sample_z_prior(model.N_UNCAL, 1,
                                   generator=torch.Generator().manual_seed(TRUE_Z_SEED_B))   # set B
true_pw = np.array([settings.TRUE_PW])
pw      = torch.tensor(true_pw, dtype=torch.float32, device=model.device)
delta   = to_numpy(model.density_sim.sample_field(*func.pw_to_params(pw),
                                                  seed=settings.TRUE_FIELD_SEED))   # (1, H, W)

print(f"Layout : reference {len(settings.REF_ANT)}, uncalibrated {model.N_UNCAL}, "
      f"known {len(settings.KNOWN_ANT)}, off {len(settings.OFF_ANT)}  (nant = {model.NANT})")
print(f"Noise  : NOISE_STD = {settings.NOISE_STD} {settings.NOISE_UNIT}, N_DAYS = {settings.N_DAYS};  "
      f"device = {model.device}")

# ---------------------------------------------------------------------------
# Science sky
# ---------------------------------------------------------------------------
bt      = model.BrightnessFromDensity().simulate_batch(1, delta)
image   = model.SkyImageFromBrightness().simulate_batch(1, bt)               # (1, H, W) [mK]
uvimage = model.UVSkyFromImage().simulate_batch(1, image)                    # (1, H, W) FFT order
noise   = model.ThermalNoiseUV().simulate_batch(1, uvimage)                  # shared by both branches


def observe(gains, uvimage):
    """Gains (1, 2 NANT), UV sky → normalised UV map, dirty image, P(k) of the dirty image."""
    stacked = model.UVTracksFromGains().simulate_batch(1, gains)
    tracked = model.TrackedUVFromSky().simulate_batch(1, uvimage, stacked)
    normed  = model.NormalisedUV().simulate_batch(1, tracked)
    x       = model.VisibilitiesWithNoise().simulate_batch(1, normed, noise)
    dirty   = model.DirtyImageFromUV().simulate_batch(1, x)
    pk      = model.PkFromDirtyImage().simulate_batch(1, dirty)
    return normed, x, dirty, pk


true_gains = model.GainsFromZ().simulate_batch(1, to_numpy(true_z))
unit_gains = to_numpy(func.unit_gains())
normed_u, x_uncal, dirty_uncal, pk_uncal = observe(true_gains, uvimage)
normed_c, x_cal,   dirty_cal,   pk_cal   = observe(unit_gains, uvimage)
true_gains_B = model.GainsFromZ().simulate_batch(1, to_numpy(true_z_B))
_, _, dirty_uncal_B, pk_uncal_B = observe(true_gains_B, uvimage)


def correct(x, g_hat, sky, gains=true_gains):
    """
    Calibrate x (the UV sky `sky` observed through `gains`) with g_hat as the x_cal node does — every
    visibility corrected by 1/(ĝ_a ĝ_b*) before gridding (model.CalibratedUV) → x_cal, image, P(k).
    """
    stacked = model.UVTracksFromGains().simulate_batch(1, gains)
    x_c = model.CalibratedUV(fixed_gains=g_hat).simulate_batch(1, x, sky, stacked, gains)
    img = model.DirtyImageFromUV().simulate_batch(1, x_c)
    return x_c, img, model.PkFromDirtyImage().simulate_batch(1, img)


z_hat = to_numpy(true_z) + np.tile([CORR_ERR[0], np.radians(CORR_ERR[1])], model.N_UNCAL) \
    * np.random.default_rng(CORR_SEED).standard_normal(to_numpy(true_z).shape)
g_hat_A = model.GainsFromZ().simulate_batch(1, z_hat)
_, dirty_corr, pk_corr = correct(x_uncal, g_hat_A, uvimage)

uv_count = to_numpy(model.UV_COUNT)[0]                                       # (2, H, W)
sampled  = uv_count > 0
g        = to_numpy(func.gains_to_complex(torch.tensor(true_gains)))[0]      # (NANT,) complex, set A
g_B      = to_numpy(func.gains_to_complex(torch.tensor(true_gains_B)))[0]    # (NANT,) complex, set B

# ---------------------------------------------------------------------------
# Power spectra: true sky, analytic T0² P_δ, dirty images
# ---------------------------------------------------------------------------
k_t, pk_true_t, _ = model.pk_measurer(torch.tensor(image, device=model.device))
k_centers = to_numpy(k_t)
pk_true   = to_numpy(pk_true_t[0])
T0        = float(model.brightness(torch.zeros(1, device=model.device)))      # Tb of δ = 0 [mK]
A, n1, n2, kb = (p.cpu() for p in func.pw_to_params(pw))
pk_analytic = T0 ** 2 * to_numpy(func.power_spectrum_2d(torch.tensor(k_centers), A, n1, n2, kb)).reshape(-1)

# ---------------------------------------------------------------------------
# Highlighted baselines and their tracks
# ---------------------------------------------------------------------------
N, L   = settings.N_PIX, settings.BOX_SIZE
NANT   = model.NANT
padded = to_numpy(model.padded)
subset_of = np.empty(padded.shape[0], int)
for s, idx in enumerate(model.config.subsetindex):
    subset_of[to_numpy(idx)] = s
on_ant = np.concatenate([settings.REF_ANT, settings.KNOWN_ANT, settings.UNCAL_ANT])


def baseline_index(i, j, n=NANT):
    """Row of (i, j), i < j, in torch.triu_indices(n, n, 1) order (the order of padded)."""
    return i * (2 * n - i - 1) // 2 + (j - i - 1)


def track_uv(b):
    """Signed UV px offsets (u, v) of baseline b's samples with t > 0, DC excluded."""
    x, y, t = padded[b]
    keep = (t > 0) & ((x != 0) | (y != 0))
    x, y = x[keep].astype(int), y[keep].astype(int)
    return np.where(x < N // 2, x, x - N), np.where(y < N // 2, y, y - N), x, y


highlights = [(i, j, 0) for i, j in HL_SUBSET0] + [(i, j, 1) for i, j in HL_SUBSET1]
print()
for i, j, s in highlights:
    b = baseline_index(i, j)
    assert i < j and subset_of[b] == s, f"baseline {i}-{j} is in subset {subset_of[b]}, not {s}"
    assert i in on_ant and j in on_ant, f"baseline {i}-{j}: an antenna is off"
    _, _, x, y = track_uv(b)
    ok = len(x) > 0 and sampled[s][y, x].all()
    print(f"[{'PASS' if ok else 'FAIL'}] baseline {i:3d}-{j:3d} (subset {s}): {len(x)} track px, all sampled in uv_count")
hl_ants = sorted({a for i, j, _ in highlights for a in (i, j)})

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
err = np.abs(normed_c[0] - uvimage[0][None] * sampled).max()
print(f"[{'PASS' if err < 1e-4 else 'FAIL'}] unit gains: UV map = uvimage on sampled px, 0 elsewhere  "
      f"(max err {err:.2e})")
if settings.NOISE_STD == 0:
    x_exact, _, _ = correct(x_uncal, true_gains, uvimage)
    err = np.abs(x_exact[0] - x_cal[0]).max() / np.abs(x_cal).max()
    print(f"[{'PASS' if err < 1e-5 else 'FAIL'}] calibrating gains A with the exact gains = unit-gain UV map "
          f"(gains cancel; max rel err {err:.1e})")
r = np.nanmedian(pk_true / np.where(pk_analytic > 0, pk_analytic, np.nan))
print(f"[{'PASS' if abs(r - 1) < 0.2 else 'FAIL'}] P(k) true sky / T0² P_δ analytic, median over bins = {r:.3f}  "
      f"(one realisation; T0 = {T0:.2f} mK)")
ref_path, dev_path = settings.DATA_DIR / "obsx_obs.npy", settings.DATA_DIR / "mock_device.npy"
if ref_path.exists() and dev_path.exists():
    mock_dev = str(np.load(dev_path))
    if mock_dev == torch.device(model.device).type and settings.NOISE_STD == 0:
        d = np.abs(dirty_uncal[0] - np.load(ref_path)).max()
        print(f"[{'PASS' if d < 1e-4 else 'FAIL'}] dirty_uncal = data/obsx_obs.npy  (max diff {d:.2e})")
    else:
        print(f"[NOTE] data/ made on {mock_dev} (or noise > 0): no comparison with data/obsx_obs.npy")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
outputs = {
    "image":               image[0],
    "true_delta":          delta,
    "true_z":              to_numpy(true_z),
    "gains":               g,
    "uv_count":            uv_count,
    "x_uncal":             x_uncal[0],
    "x_cal":               x_cal[0],
    "dirty_uncal":         dirty_uncal[0],
    "dirty_cal":           dirty_cal[0],
    "pk_uncal":            pk_uncal[0],
    "pk_cal":              pk_cal[0],
    "dirty_corr":          dirty_corr[0],
    "pk_corr":             pk_corr[0],
    "true_z_B":            to_numpy(true_z_B),
    "gains_B":             g_B,
    "dirty_uncal_B":       dirty_uncal_B[0],
    "pk_uncal_B":          pk_uncal_B[0],
    "pk_true":             pk_true,
    "pk_analytic":         pk_analytic,
    "k":                   k_centers,
    "highlight_baselines": np.array(highlights),
}
print()
for name, arr in outputs.items():
    np.save(OUT / f"{name}.npy", arr)
    print(f"Saved test/{name + '.npy':24s} shape {tuple(arr.shape)}  {arr.dtype}")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
INK, INK2, GRID, BAD = "#0b0b0b", "#52514e", "#e4e3df", "#e8e8e8"
BLUE, ORANGE, AQUA, PLUM = "#2a78d6", "#eb6834", "#1baf7a", "#7a3e9d"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False,
})
IMG_EXT = [0, L, L, 0]
UV_EXT  = [-N // 2 - 0.5, N // 2 - 0.5, N // 2 - 0.5, -N // 2 - 0.5]
# one colour per highlighted baseline; an antenna takes the colour of its baseline (reference: black)
HL_COLS = ["#d62728", "#9467bd", "#ff7f0e", "#17a2b8", "#8c564b", "#e377c2"]
bl_col  = {(i, j): HL_COLS[n] for n, (i, j, _) in enumerate(highlights)}
ant_col, ant_bl = {}, {}
for i, j, _ in highlights:
    for a in (i, j):
        ant_col.setdefault(a, bl_col[(i, j)])
        ant_bl.setdefault(a, []).append(f"{i}–{j}")
ant_col[settings.REF_ANT[0]] = INK


def cm(name):
    c = plt.get_cmap(name).copy()
    c.set_bad(BAD)
    return c


def panel(fig, ax, a, title, label, norm, cmap="RdBu_r", ext=IMG_EXT, uv=False):
    im = ax.imshow(a, cmap=cm(cmap), norm=norm, extent=ext, interpolation="nearest")
    ax.set_title(title, loc="left")
    ax.set_xlabel("u [px from DC]" if uv else "x [Mpc]")
    ax.set_ylabel("v [px from DC]" if uv else "y [Mpc]")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label, fontsize=8, color=INK2)
    cb.outline.set_visible(False)


def sym(*arrs):
    m = max(np.abs(a).max() for a in arrs)
    return TwoSlopeNorm(0, -m, m)


def cfmt(c):
    return f"{c.real:+.3f}{c.imag:+.3f}i"


def polar(c):
    return f"{abs(c):.2f}∠{np.degrees(np.angle(c)):+.0f}°"


def make_figure(image, dirty_cal, dirty_uncal, dirty_uncal_B, dirty_corr, pk_true, pk_cal, pk_uncal,
                pk_uncal_B, pk_corr, pk_analytic, pk_label, sky_title, fname, k_break=None):
    """The overview figure for one true sky (everything else — tracks, gains — is shared)."""
    sky0 = image[0] - image[0].mean()
    show = lambda pk: to_numpy(func.drop_roundoff_bins(torch.tensor(pk)))   # hide FFT round-off bins
    fig = plt.figure(figsize=(47, 15), constrained_layout=True)
    gs  = fig.add_gridspec(3, 9, height_ratios=[1, 1, 0.9])
    # every image has its own symmetric colour scale (±max|·|): the uncalibrated images can be much
    # fainter than the calibrated ones (random gain phases cancel in dense UV cells), so compare
    # amplitudes by the colour bars and the rms in the titles, not by the colours
    for s in range(2):
        a = [fig.add_subplot(gs[s, c]) for c in range(9)]
        panel(fig, a[0], sky0, f"true sky − mean  (rms {sky0.std():.2f} mK)", "Tb [mK]", sym(sky0))
        # UV tracks: coverage in greys, highlighted baselines on top
        panel(fig, a[1], np.fft.fftshift(np.where(sampled[s], uv_count[s], np.nan)),
              f"UV tracks, subset {s}  ({sampled[s].mean():.1%} of px)", "30 s integrations / px",
              LogNorm(1, uv_count.max()), cmap="Greys", ext=UV_EXT, uv=True)
        for i, j, ss in highlights:
            if ss != s:
                continue
            u, v, _, _ = track_uv(baseline_index(i, j))
            col = bl_col[(i, j)]
            a[1].plot(u, v, "-", color=col, lw=1.6, marker="s", ms=2.5,
                      label=f"{i}–{j}  A: {polar(g[i] * np.conj(g[j]))}   B: {polar(g_B[i] * np.conj(g_B[j]))}")
            a[1].plot(-u, -v, "--", color=col, lw=1.2, marker="s", ms=2.5, mfc="none")
        a[1].set_xlim(-30, 30); a[1].set_ylim(30, -30)
        a[1].legend(loc="lower left", fontsize=7, title="gᵢgⱼ* on solid (u,v); conj on dashed (−u,−v)",
                    title_fontsize=7, facecolor="#fcfcfb", framealpha=0.85, frameon=True)
        panel(fig, a[2], dirty_cal[0, s], f"dirty CALIBRATED (g = 1), subset {s}  (rms {dirty_cal[0, s].std():.2f})",
              "Tb [mK]", sym(dirty_cal[0, s]))
        panel(fig, a[3], dirty_uncal[0, s], f"dirty UNCALIBRATED, gains A, subset {s}  (rms {dirty_uncal[0, s].std():.2f})",
              "Tb [mK]", sym(dirty_uncal[0, s]))
        panel(fig, a[4], dirty_uncal_B[0, s], f"dirty UNCALIBRATED, gains B, subset {s}  (rms {dirty_uncal_B[0, s].std():.2f})",
              "Tb [mK]", sym(dirty_uncal_B[0, s]))
        panel(fig, a[5], dirty_corr[0, s],
              f"CORRECTED A (ĝ = g·err, σr {CORR_ERR[0]:g}, σθ {CORR_ERR[1]:g}°), subset {s}  "
              f"(rms {dirty_corr[0, s].std():.2f})", "Tb [mK]", sym(dirty_corr[0, s]))
        diff, diff_B = dirty_uncal[0, s] - dirty_cal[0, s], dirty_uncal_B[0, s] - dirty_cal[0, s]
        panel(fig, a[6], diff, f"uncalibrated A − calibrated, subset {s}", "Tb [mK]", sym(diff))
        panel(fig, a[7], diff_B, f"uncalibrated B − calibrated, subset {s}", "Tb [mK]", sym(diff_B))
        # P(k) of this subset
        p = a[8]
        p.loglog(k_centers, pk_analytic, "-", color=INK2, lw=2, label=pk_label)
        p.loglog(k_centers, pk_true, "o", color=AQUA, ms=4, label="true sky (all modes)")
        p.loglog(k_centers, show(pk_cal[0, s]), "s-", color=BLUE, ms=3.5, lw=1, label="dirty calibrated (g = 1)")
        p.loglog(k_centers, show(pk_uncal[0, s]), "^-", color=ORANGE, ms=4, lw=1, label="dirty uncalibrated, gains A")
        p.loglog(k_centers, show(pk_uncal_B[0, s]), "D-", color=PLUM, ms=3.5, lw=1, label="dirty uncalibrated, gains B")
        p.loglog(k_centers, show(pk_corr[0, s]), "v-", color=INK, ms=3.5, lw=1,
                 label=f"corrected A (ĝ ≈ g: σr {CORR_ERR[0]:g}, σθ {CORR_ERR[1]:g}°)")
        if k_break is not None:
            p.axvline(k_break, color=INK2, lw=1, ls=":")
            p.text(k_break * 1.05, np.nanmax(pk_analytic) * 0.3, "k_break", color=INK2, fontsize=8)
        p.set_ylim(bottom=max(p.get_ylim()[0], np.nanmax(pk_true) * 1e-6))   # keep e^(−k²σ²) tails readable
        p.set_xlabel("k [Mpc⁻¹]"); p.set_ylabel("P(k) [mK² Mpc²]")
        p.set_title(f"P(k), subset {s}  (dirty: sampled UV modes only)", loc="left")
        p.grid(True, which="major", color=GRID, lw=0.6); p.legend(fontsize=8, loc="lower left")

    # ---- row 2: gain table + gain scatter ----
    bottom = gs[2, :].subgridspec(1, 3, width_ratios=[1.6, 1, 0.3])
    at = fig.add_subplot(bottom[0]); at.axis("off")
    rows, cols_ = [], []
    for a in hl_ants:
        role = "reference" if a in settings.REF_ANT else ("uncalibrated" if a in settings.UNCAL_ANT else "known")
        subs = sorted({s for i, j, s in highlights if a in (i, j)})
        bls = ", ".join(ant_bl[a]) if len(ant_bl[a]) <= 2 else f"0–j (all {len(ant_bl[a])} drawn)"
        rows.append([str(a), role,
                     cfmt(g[a]), f"{abs(g[a]):.3f}", f"{np.degrees(np.angle(g[a])):+.1f}",
                     cfmt(g_B[a]), f"{abs(g_B[a]):.3f}", f"{np.degrees(np.angle(g_B[a])):+.1f}",
                     bls, ", ".join(map(str, subs))])
        cols_.append(ant_col[a])
    tab = at.table(cellText=rows, colLabels=["antenna", "role", "g  A", "|g|  A", "arg g [°]  A",
                                             "g  B", "|g|  B", "arg g [°]  B", "baseline drawn", "subset"],
                   colWidths=[0.07, 0.11, 0.13, 0.07, 0.09, 0.13, 0.07, 0.09, 0.14, 0.06],
                   loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1, 1.6)
    for (r_, c_), cell in tab.get_celld().items():
        cell.set_edgecolor(GRID)
        if r_ == 0:
            cell.set_text_props(weight="bold", color=INK)
        else:
            cell.set_text_props(color=cols_[r_ - 1], weight="bold" if c_ in (0, 2, 5) else "normal")
    at.set_title(f"True gains g = (1 + r) e^(iθ), r ~ N(0, {settings.GAIN_R_STD:g}²), θ ~ U(-π, π), of the antennas "
                 f"whose baselines are drawn above;  A: prior draw seed "
                 f"{settings.TRUE_Z_SEED},  B: prior draw seed {TRUE_Z_SEED_B};  baseline i–j carries gᵢgⱼ*",
                 loc="left")

    # ---- row 2: all uncalibrated gains, highlighted ones coloured ----
    a = fig.add_subplot(bottom[1])
    gu, gu_B = g[settings.UNCAL_ANT], g_B[settings.UNCAL_ANT]
    a.plot(np.abs(gu), np.degrees(np.angle(gu)), "o", color="#b9b8b4", ms=4, label=f"all {model.N_UNCAL} uncalibrated, A")
    a.plot(np.abs(gu_B), np.degrees(np.angle(gu_B)), "s", color="#b9b8b4", ms=4, mfc="none",
           label=f"all {model.N_UNCAL} uncalibrated, B")
    for ant in hl_ants:
        pA = (abs(g[ant]), np.degrees(np.angle(g[ant])))
        pB = (abs(g_B[ant]), np.degrees(np.angle(g_B[ant])))
        a.plot([pA[0], pB[0]], [pA[1], pB[1]], "-", color=ant_col[ant], lw=0.8, alpha=0.6)   # same antenna, A → B
        a.plot(*pA, "o", color=ant_col[ant], ms=8, mec="white")
        a.plot(*pB, "s", color=ant_col[ant], ms=7, mfc="white", mew=1.8)
        a.annotate(str(ant), pA, (5, 4), textcoords="offset points", color=ant_col[ant], fontsize=9, weight="bold")
    a.set_xlabel("|g|"); a.set_ylabel("arg g [°]")
    a.set_title("true gains: highlighted antennas (● A, □ B, line joins the same antenna)", loc="left")
    a.grid(True, color=GRID, lw=0.6); a.legend(fontsize=8, loc="lower right")

    fig.suptitle(f"One mock observation: ref {len(settings.REF_ANT)}, uncal {model.N_UNCAL}, "
                 f"off {len(settings.OFF_ANT)} antennas;  NOISE_STD = {settings.NOISE_STD};  "
                 f"true sky: {sky_title}", x=0.01, ha="left")
    fig.savefig(OUT / fname, dpi=100)
    plt.close(fig)
    print(f"Saved test/{fname}   rms [mK]: true sky − mean {sky0.std():.3f};  "
          f"dirty cal {dirty_cal[0, 0].std():.3f}, {dirty_cal[0, 1].std():.3f};  "
          f"dirty uncal A {dirty_uncal[0, 0].std():.3f}, {dirty_uncal[0, 1].std():.3f};  "
          f"dirty uncal B {dirty_uncal_B[0, 0].std():.3f}, {dirty_uncal_B[0, 1].std():.3f};  "
          f"corrected A {dirty_corr[0, 0].std():.3f}, {dirty_corr[0, 1].std():.3f}")


print()
make_figure(image, dirty_cal, dirty_uncal, dirty_uncal_B, dirty_corr, pk_true, pk_cal, pk_uncal, pk_uncal_B,
            pk_corr, pk_analytic,
            "analytic T0² P_δ(k)  (TRUE_PW)", f"21-cm field, TRUE_PW = {settings.TRUE_PW}",
            "dirty_images.png", k_break=10 ** settings.TRUE_PW[3])

# ---------------------------------------------------------------------------
# Same observation (same gains, tracks, noise) of a Gaussian blob at the beam centre
# ---------------------------------------------------------------------------
image_g   = to_numpy(GAUSS_PEAK * func.gaussian_2d(size=N, sigma=GAUSS_SIGMA_PX, device=model.device))[None]
uvimage_g = model.UVSkyFromImage().simulate_batch(1, image_g)
_, x_uncal_g, dirty_uncal_g, pk_uncal_g = observe(true_gains, uvimage_g)
_, dirty_corr_g, pk_corr_g = correct(x_uncal_g, g_hat_A, uvimage_g)
_, _, dirty_uncal_gB, pk_uncal_gB = observe(true_gains_B, uvimage_g)
_, _, dirty_cal_g,   pk_cal_g   = observe(unit_gains, uvimage_g)
pk_true_g = to_numpy(model.pk_measurer(torch.tensor(image_g, device=model.device))[1][0])
# P(k) = |rfft2(img − mean, ortho)|² dx²;  Σ pixels = 2π σ² A  →  (2π σ² A / N)² exp(−k² σ²) dx²
dx, s_mpc = L / N, GAUSS_SIGMA_PX * L / N
pk_analytic_g = (2 * np.pi * GAUSS_SIGMA_PX ** 2 * GAUSS_PEAK / N) ** 2 * np.exp(-(k_centers * s_mpc) ** 2) * dx ** 2
make_figure(image_g, dirty_cal_g, dirty_uncal_g, dirty_uncal_gB, dirty_corr_g, pk_true_g, pk_cal_g, pk_uncal_g,
            pk_uncal_gB, pk_corr_g, pk_analytic_g,
            "analytic (2πσ²A/N)² e^(−k²σ²) dx²",
            f"Gaussian blob, peak {GAUSS_PEAK:g} mK, σ = {GAUSS_SIGMA_PX:g} px ({s_mpc:g} Mpc), beam centre",
            "dirty_images_gauss.png")
print(f"\nDone. Output in {OUT}")

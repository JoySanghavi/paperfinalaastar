"""
Thumbnail panels for the overview figure (fig:overviewbasic in paper_gaussian.tex).

Replaces the four \\schemplaceholder boxes:
  obs_image.pdf    I_obs : dirty uncalibrated science image, UV subset 0         (data/obsx_obs.npy)
  calibrator.pdf   V_cal : calibrator visibilities gridded on the uv tracks       (data/V_ref_obs.npy)
  pk_sample.pdf    one posterior sample of P(k) vs the analytic truth             (output/RUN + data/true_pw.npy)
  gain_sample.pdf  one posterior sample of the gains vs the true gains            (output/RUN + data/true_z.npy)

Made for the schematic: transparent background (the tikz panel fill shows through), no colour
bars, no axes on the images, axis labels but no tick numbers on the line plots. Each figure is
drawn at about its printed size so the 7 pt text matches the tikz \\scriptsize labels:
    \\includegraphics[height=2.6cm]{../Analysisimages/obs_image.pdf}     % images are square
    \\includegraphics[height=2.6cm]{../Analysisimages/calibrator.pdf}
    \\includegraphics[width=3.0cm]{../Analysisimages/pk_sample.pdf}
    \\includegraphics[width=3.0cm]{../Analysisimages/gain_sample.pdf}
PNG previews are written next to the PDFs.

Run from anywhere:
    python paperdraft/Analysisimages/make_overview_panels.py
"""

import glob
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import functionlistnew as func                                # noqa: E402
import gain_formats                                           # noqa: E402
import settings                                               # noqa: E402

RUN      = "run_06"     # posterior samples used (same run as notebooks/plot_posteriors.ipynb).
                       # Any run: its gain format (square / polar_warp / r_theta, src/gain_formats.py)
                       # is read from output/RUN/config.yml. The true gains are drawn only if that
                       # format equals the current config.yml's (data/true_z.npy is in that format).
RNG_SEED = 3            # picks the one posterior sample shown in both P(k) and gain panels
SUBSET   = 0            # UV subset shown for I_obs (0 = full array, 1 = antennas 90-106 only)

DATA = ROOT / "data"
OUT  = HERE

# ---------------------------------------------------------------------------
# Style: colours of the tikz figure (dataC, psC, gC), transparent background
# ---------------------------------------------------------------------------
DATA_C, PS_C, G_C, SBI_C = "#3B6FB6", "#D1495B", "#E08E2B", "#555555"   # dataC psC gC sbiC
INK, INK2 = "#333333", SBI_C


def palette_cmap(name, low, mid, high):
    """Soft diverging map: deep(low) → low → pale(low) → white → pale(high) → high → deep(high).
    The pale steps keep most pixels light so the thumbnail is not a harsh red/blue noise field."""
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    deep = lambda c: tuple(0.75 * np.array(to_rgb(c)))                    # noqa: E731
    pale = lambda c: tuple(0.35 * np.array(to_rgb(c)) + 0.65)             # noqa: E731
    cm = LinearSegmentedColormap.from_list(name, [(0, deep(low)), (0.2, low), (0.38, pale(low)),
                                                  (0.5, mid), (0.62, pale(high)), (0.8, high),
                                                  (1, deep(high))])
    cm.set_bad("none")                                                    # transparent
    return cm


SKY_CMAP = palette_cmap("sky", DATA_C, "white", PS_C)    # science image: data blue ↔ P(k) red
CAL_CMAP = palette_cmap("cal", DATA_C, "white", G_C)     # calibrator:    data blue ↔ gain orange
plt.rcParams.update({
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    "savefig.transparent": True,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "legend.frameon": False,
    # Computer Modern (LaTeX) for text and math, to match the tikz labels of the figure
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
})
IMG_SIZE  = (1.05, 1.05)   # inches ≈ 2.7 cm square (data boxes are 3.2 × 2.6 cm)
PLOT_SIZE = (1.25, 1.0)    # inches ≈ 3.2 × 2.5 cm (output boxes are 3.0 × 2.4 cm)


def save(fig, name):
    # dpi also matters for the PDF: images are rasterised at this resolution (default 100 dpi → blurry)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01, dpi=600, transparent=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.01, dpi=600, transparent=True)
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def image_axes():
    """Square axes filling the figure, no ticks; returns (fig, ax)."""
    fig = plt.figure(figsize=IMG_SIZE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def bare_axes(ax):
    """Line-plot axes: left/bottom spines and labels only, no tick marks or numbers."""
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False, which="both")
    ax.minorticks_off()


def arrow_axes(ax, lw=0.9):
    """Darker, thicker left/bottom spines ending in arrowheads (like the tikz sketch axes)."""
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(lw)
    kw = dict(color=INK, ms=3.2, clip_on=False, zorder=10)
    # axes coordinates (the spines sit on the axes edges): data coordinates would put the x-arrow
    # at y = 0, i.e. log(0) = -inf on the log P(k) axis
    ax.plot(1, 0, ">", transform=ax.transAxes, **kw)               # x-axis arrow, at the right end
    ax.plot(0, 1, "^", transform=ax.transAxes, **kw)               # y-axis arrow, at the top end


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
obsx    = np.load(DATA / "obsx_obs.npy")            # (2, H, W) dirty uncalibrated images [mK]
V_ref   = np.load(DATA / "V_ref_obs.npy")           # (NANT, NANT) calibrator visibilities
k       = np.load(DATA / "true_k.npy")              # (n_bins,) [Mpc^-1]
true_pw = np.load(DATA / "true_pw.npy")             # (1, 4) [log10 A, n1, n2, log10 k_b]
true_z  = np.load(DATA / "true_z.npy")[0]           # (2 N_uncal,) current format: (r, θ) per antenna

files = sorted(glob.glob(str(ROOT / "output" / RUN / "samples" / "posterior" / "*.npz")))
assert files, f"no posterior samples in output/{RUN}/samples/posterior"
pick = np.random.default_rng(RNG_SEED).integers(len(files))
sample = np.load(files[pick])
pw_s, z_s = sample["pw"], sample["z"]
print(f"[{RUN}] {len(files)} samples, showing {Path(files[pick]).name}: pw = {np.round(pw_s, 3)}")


import yaml                                                   # noqa: E402
FMT       = gain_formats.detect_format(yaml.safe_load((ROOT / "output" / RUN / "config.yml").read_text()))
CUR_FMT   = gain_formats.current_format()
HAS_TRUTH = FMT == CUR_FMT
print(f"[INFO] {RUN} gain format {FMT}: {gain_formats.FORMATS[FMT]}")
if not HAS_TRUTH:
    print(f"[WARN] {RUN} is in the {FMT} format, data/true_z.npy in {CUR_FMT}: "
          f"the gain panel shows the sample only, without the true gains")


def to_gains(z, fmt):
    """z (2 N_uncal,) in format fmt → complex gains of the uncalibrated antennas."""
    return gain_formats.z_to_complex_gains(fmt, np.asarray(z)[None])[0]


def p_delta(pw):
    """Analytic broken power law P_δ(k) [Mpc²] at the bin centres k."""
    A, n1, n2, kb = func.pw_to_params(torch.as_tensor(np.atleast_2d(pw), dtype=torch.float64))
    kk = torch.as_tensor(k, dtype=torch.float64)[None, :, None]   # power_spectrum_2d wants (..., H, W)
    return func.power_spectrum_2d(kk, A, n1, n2, kb).numpy().reshape(-1)


# T0² from the reference analytic spectrum written by scripts/gen_test_dirty_images.py (T0² P_δ),
# so the brightness model (and CUDA) need not be imported here.
pk_analytic_ref = np.load(DATA / "test" / "pk_analytic.npy")
T0sq = float(np.median(pk_analytic_ref / p_delta(true_pw)))
pk_true   = T0sq * p_delta(true_pw)
pk_sample = T0sq * p_delta(pw_s)
rel = np.max(np.abs(pk_true / pk_analytic_ref - 1))
print(f"[{'PASS' if rel < 1e-4 else 'FAIL'}] T0² P_δ(true) vs data/test/pk_analytic.npy, "
      f"max rel diff {rel:.1e} (T0 = {np.sqrt(T0sq):.2f} mK)")

g_s    = to_gains(z_s, FMT)
g_true = to_gains(true_z, CUR_FMT) if HAS_TRUTH else None
if HAS_TRUTH:
    print(f"[INFO] mean |g_sample - g_true| = {np.mean(np.abs(g_s - g_true)):.3f} "
          f"over {len(g_true)} antennas")

# ---------------------------------------------------------------------------
# I_obs: dirty uncalibrated science image (no axes, thin frame)
# ---------------------------------------------------------------------------
img = obsx[SUBSET]
vmax = np.percentile(np.abs(img), 99.8)
fig, ax = image_axes()
ax.imshow(img, cmap=SKY_CMAP, norm=TwoSlopeNorm(0, -vmax, vmax), interpolation="bicubic")
ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=DATA_C, lw=0.8))
save(fig, "obs_image")

# ---------------------------------------------------------------------------
# V_cal: calibrator visibilities on the uv plane, along the baseline tracks
# V_ref_obs holds one (track-averaged) value per baseline. Grid V_pq onto its track at +u and
# conj(V_pq) = V_qp at −u, weighted by integrations t, and divide by the unit-gain count per cell
# (the normalisation of the UV-map path, UnitUVMapGenerator) → time-averaged visibility per cell.
# For this point-like calibrator the sky term is flat, so |V| = S0 |g_p g_q*| (cell mean): the
# pattern is the gains. Verified equal to S0 · UVMapGenerator(g) / UnitUVMapGenerator to 4e-7.
# Tracks: padded[k] = (x, y, t) of baseline k in triu_indices(nant, 1) order, FFT order.
# ---------------------------------------------------------------------------
padded = torch.load(settings.PADDED_PATH, map_location="cpu", weights_only=True).numpy()
N = settings.N_PIX
iu, ju = np.triu_indices(V_ref.shape[0], 1)
assert len(iu) == padded.shape[0], "padded tracks do not match the antenna count of V_ref_obs"
# observed baselines of UV subset SUBSET (same subset as I_obs; split as in the pipeline)
in_subset = np.zeros(len(iu), bool)
in_subset[func.split_indices(len(iu), settings.N_SUBSETS)[SUBSET].cpu().numpy()] = True
obs = (np.abs(V_ref[iu, ju]) > 0) & in_subset
Vb = V_ref[iu, ju][obs]
xt, yt, tt = padded[obs, 0].astype(int), padded[obs, 1].astype(int), padded[obs, 2]
tt = tt * ((xt != 0) | (yt != 0))                              # DC never used (drop_dc)
num, cnt = np.zeros(N * N, complex), np.zeros(N * N)
for idx, val in ((yt * N + xt, Vb), (((-yt) % N) * N + (-xt) % N, Vb.conj())):   # +u and −u
    np.add.at(num, idx.ravel(), (tt * val[:, None]).ravel())
    np.add.at(cnt, idx.ravel(), tt.ravel())
uv_fft = np.where(cnt > 0, num / np.where(cnt > 0, cnt, 1), np.nan).reshape(N, N)   # FFT order
amp = np.abs(np.fft.fftshift(uv_fft))
v0 = np.nanmedian(amp)                                         # typical cell |V| ≈ S0 (colour centre)
print(f"[INFO] V_cal on uv: {obs.sum()} baselines, {np.isfinite(amp).sum()} cells, "
      f"|V|/median 1/99 pct = {np.round(np.nanpercentile(amp / v0, [1, 99]), 2)}")

ZOOM = int(np.nanmax(np.abs(np.argwhere(np.isfinite(amp)) - N // 2))) + 1   # px from DC
zs = slice(N // 2 - ZOOM, N // 2 + ZOOM + 1)
fig, ax = image_axes()
# diverging about the typical |V|, range ≈ 1-99 pct of the cells, symmetric in log.
# nearest: each uv cell is one gridded measurement, drawn as a block (no interpolation between
# cells). Unsampled cells, incl. the central hole (no baselines shorter than the station
# spacing, DC dropped), stay transparent (the panel fill shows through).
ax.imshow(np.ma.masked_invalid(amp[zs, zs] / v0)[::-1], cmap=CAL_CMAP,
          norm=TwoSlopeNorm(1.0, 1 / 1.8, 1.8), interpolation="nearest")
ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=DATA_C, lw=0.8))
save(fig, "calibrator")

# ---------------------------------------------------------------------------
# Calibrator dirty image: iFFT of the gridded, gain-weighted visibilities above (unsampled
# cells = 0), the same uv_to_image(mask(g) · FFT(sky)) path as the dirty images in data/test.
# For the point-like calibrator this is the gain-corrupted PSF. With the polar gain prior the
# phases are uniform on the circle, so the PSF is scrambled and need not peak on the phase centre
# (it did for the old near-unit gains): the peak position is reported, not checked. The image must
# still be real (Hermitian uv data).
# ---------------------------------------------------------------------------
dirty_cal_c = func.uv_to_image(torch.from_numpy(np.nan_to_num(uv_fft))).numpy()
dirty_cal = dirty_cal_c.real
peak_yx = np.unravel_index(np.argmax(dirty_cal), dirty_cal.shape)
imag_rel = np.abs(dirty_cal_c.imag).max() / np.abs(dirty_cal).max()
print(f"[INFO] calibrator dirty image peaks at {tuple(int(v) for v in peak_yx)} "
      f"(phase centre {N // 2, N // 2}; gain phases scramble the PSF)")
print(f"[{'PASS' if imag_rel < 1e-6 else 'FAIL'}] calibrator dirty image is real: max |imag| / max |real| = {imag_rel:.1e}")

pk = dirty_cal.max()
yy, xx = np.indices(dirty_cal.shape) - N // 2
rr = np.hypot(yy, xx)
print(f"[INFO] calibrator PSF (subset {SUBSET}): first negative ring {dirty_cal[rr < 6].min() / pk:+.2f} of peak, "
      f"rms beyond r = 8 px {dirty_cal[rr > 8].std() / pk:.3f} of peak")

CZ = 32                                                        # zoom ±32 px = ±128 Mpc
czs = slice(N // 2 - CZ, N // 2 + CZ + 1)
fig, ax = image_axes()
# linear, symmetric about 0: the sidelobes appear at their true level relative to the peak
ax.imshow(dirty_cal[czs, czs] / pk, cmap=CAL_CMAP, norm=TwoSlopeNorm(0, -1, 1),
          interpolation="bicubic")
ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=DATA_C, lw=0.8))
save(fig, "calibrator_image")

# ---------------------------------------------------------------------------
# P(k): one posterior sample vs the analytic truth (shape only, no tick numbers)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=PLOT_SIZE)
ax.loglog(k, pk_true, "--", color=SBI_C, lw=1.0, label="truth")
ax.loglog(k, pk_sample, "-", color=PS_C, lw=1.5, label="sample")
bare_axes(ax)                                                  # log axes: no 0, no tick numbers
arrow_axes(ax)
ax.set_xlabel(r"$k$", labelpad=2); ax.set_ylabel(r"$P(k)$", labelpad=2)
ax.legend(loc="lower left", handlelength=1.5, borderaxespad=0.3, labelspacing=0.2)
save(fig, "pk_sample")

# ---------------------------------------------------------------------------
# Gains: one posterior sample vs the true gains in the complex plane
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=PLOT_SIZE)
ax.axhline(0, color=INK2, lw=0.4, ls=":", zorder=0); ax.axvline(0, color=INK2, lw=0.4, ls=":", zorder=0)
# no connecting lines (too busy at 3 cm): truth as small grey rings, the sample as orange dots
if HAS_TRUTH:
    ax.scatter(g_true.real, g_true.imag, s=9, facecolors="none", edgecolors="#9a9a9a", linewidths=0.45,
               label="truth")
ax.scatter(g_s.real, g_s.imag, s=3.5, color=G_C, edgecolors="none", alpha=0.95, label="sample",
           zorder=3)
# Phases are uniform on the circle, so the gains fill an annulus around 0: symmetric limits,
# unit circle (|g| = 1, dotted) in place of the Re g = 1 line; equal aspect via the box
allg = g_s if g_true is None else np.concatenate([g_true, g_s])
lim = np.abs(allg).max() + 0.12
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color=INK2, lw=0.4, ls=":", zorder=0))
ax.set_aspect("equal", adjustable="box")
arrow_axes(ax)
# only the reference values: Re g = -1, 0, 1 and Im g = -1, 0, 1
ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
ax.tick_params(length=2, width=0.6, pad=1, labelsize=6, colors=INK)
ax.set_xlabel(r"$\Re(g)$", labelpad=1); ax.set_ylabel(r"$\Im(g)$", labelpad=1)
ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 0.98), handletextpad=0.1,
          columnspacing=0.8, borderaxespad=0.0, markerscale=1.4)
save(fig, "gain_sample")

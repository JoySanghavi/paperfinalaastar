"""
Sky -> normalised uv map -> observed image, for the 21-cm field and the reference calibrator
(replaces Images/g_sky.png + Images/Antennae tracks.jpeg in paper_gaussian.tex).

    2-1-2 layout:   21-cm sky δT_b  ─╲                          ╱─▶  dirty image (uncalibrated)
                                       ▶ normalised uv map  Ḡ ─
                    calibrator sky  ─╱   (one panel)             ╲─▶  dirty calibrator image

The centre panel is the pipeline's normalised uv map
    Ḡ(u) = UVMapGenerator(g) / UnitUVMapGenerator = <g_p g_q*>_t  on the sampled cells, 0 elsewhere,
the same for both skies (same tracks, same gains). Each dirty image is I = F^-1[ Ḡ · F[T] ] = B_g * T
(checked against data/obsx_obs.npy). The maths sits along the arrows.

All five panels have the same size; the four images share the same physical extent (512 Mpc) and
are in mK. Colours as make_overview_panels.py (SKY_CMAP science, CAL_CMAP calibrator / gains).
UV subset SUBSET (0 = full array), same as the overview thumbnails.

Writes next to this script:
    sky_panel_{tb,dirty,uv,calsky,dirtycal}.pdf   the five panels (image, axes, colour bar), each
                                                  at its print size (+ .png previews)
    sky_observation_tikz.tex                      a tikzpicture that places them at 1:1 and draws
                                                  the arrows and the maths in TikZ; exactly
                                                  \\textwidth (iopjournal, 153 mm) wide
Paste the tikzpicture into a figure environment (see paperdraft/newerstuff.tex).

Run from anywhere:
    python paperdraft/Analysisimages/make_sky_figure.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm, to_rgb
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import functionlistnew as func                                # noqa: E402
import settings                                               # noqa: E402

SUBSET = 0
DATA   = ROOT / "data"
OUT    = HERE

# ---------------------------------------------------------------------------
# Style (palette and fonts of make_overview_panels.py; white background, full axes)
# ---------------------------------------------------------------------------
DATA_C, PS_C, G_C, INK = "#3B6FB6", "#D1495B", "#E08E2B", "#333333"


def palette_cmap(name, low, mid, high):
    deep = lambda c: tuple(0.75 * np.array(to_rgb(c)))                    # noqa: E731
    pale = lambda c: tuple(0.35 * np.array(to_rgb(c)) + 0.65)             # noqa: E731
    cm = LinearSegmentedColormap.from_list(name, [(0, deep(low)), (0.2, low), (0.38, pale(low)),
                                                  (0.5, mid), (0.62, pale(high)), (0.8, high),
                                                  (1, deep(high))])
    cm.set_bad("none")        # masked (unsampled) cells transparent → the axes face colour shows
    return cm


SKY_CMAP = palette_cmap("sky", DATA_C, "white", PS_C)
CAL_CMAP = palette_cmap("cal", DATA_C, "white", G_C)
CAL_SEQ  = ListedColormap(CAL_CMAP(np.linspace(0.5, 1.0, 256)), "calseq")   # white → gain orange
plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
    "ytick.major.size": 2,
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
})

# ---------------------------------------------------------------------------
# Data and the pipeline's normalised uv map  Ḡ = uvmap / unit uvmap
# ---------------------------------------------------------------------------
N, L = settings.N_PIX, settings.BOX_SIZE
Tb     = np.load(DATA / "image.npy")                           # (H, W) true 21-cm sky [mK]
dirty  = np.load(DATA / "obsx_obs.npy")[SUBSET]                # (H, W) dirty image, true gains [mK]
true_z = torch.from_numpy(np.load(DATA / "true_z.npy"))       # (1, 2 N_UNCAL)

padded = torch.load(settings.PADDED_PATH, map_location="cpu", weights_only=True)
config = func.SimulationConfig(nant=func.nant_from_padded(padded), padded=padded, device="cpu",
                               subsetindex=func.split_indices(padded.shape[0], settings.N_SUBSETS))
gains  = func.theta_to_gains(true_z)                           # (1, 2 NANT) interleaved
uvmap  = func.UVMapGenerator(config)(gains)[0, SUBSET]         # Σ t g_p g_q*  per cell
unit   = func.UnitUVMapGenerator(config)()[0, SUBSET].real     # Σ t           per cell (n_B)
G_uv   = torch.where(unit > 0, uvmap / unit.clamp(min=1e-30), torch.zeros_like(uvmap))  # FFT order


def observe(sky):
    """Dirty image [mK] of a sky [mK]: F^-1[ Ḡ · F[sky] ] (the UV-map path of the pipeline)."""
    sky = torch.as_tensor(sky, dtype=torch.float32)
    return func.uv_to_image(G_uv * func.image_to_uv(sky[None])[0]).real.numpy()


# checks: tracks = data/test/uv_count.npy; Ḡ·F[δT_b] reproduces the stored dirty image
ref_count = DATA / "test" / "uv_count.npy"
if ref_count.exists():
    rc = np.load(ref_count)[SUBSET]
    ok = np.array_equal(rc > 0, unit.numpy() > 0)
    print(f"[{'PASS' if ok else 'WARN'}] sampled uv cells match data/test/uv_count.npy "
          f"({int((unit > 0).sum())} cells)")
err = np.abs(observe(Tb) - dirty).max()
print(f"[{'PASS' if err < 1e-3 else 'FAIL'}] F^-1[G F[dT_b]] = data/obsx_obs.npy[{SUBSET}] "
      f"(max |diff| = {err:.1e} mK, rms {dirty.std():.2f} mK)")

cal_sky   = settings.CALIBRATOR_FLUX * func.gaussian_2d(N, settings.CALIBRATOR_SIGMA).numpy()
dirty_cal = observe(cal_sky)
peak_yx = np.unravel_index(np.argmax(dirty_cal), dirty_cal.shape)
print(f"[{'PASS' if peak_yx == (N // 2, N // 2) else 'FAIL'}] calibrator dirty image peaks at "
      f"{tuple(int(v) for v in peak_yx)} (phase centre {(N // 2, N // 2)}), "
      f"{dirty_cal.max():.3f} mK")

G_abs = np.abs(np.fft.fftshift(G_uv.numpy()))
sampled = np.fft.fftshift(unit.numpy()) > 0
D_c = func.comoving_distance(settings.REDSHIFT)
du  = D_c / L                                                  # wavelengths per uv cell (Δk = 2π/L)
ZOOM = int(np.max(np.abs(np.argwhere(sampled) - N // 2))) + 2
zs = slice(N // 2 - ZOOM, N // 2 + ZOOM + 1)
uv_ext = np.array([-ZOOM - 0.5, ZOOM + 0.5, -ZOOM - 0.5, ZOOM + 0.5]) * du
print(f"[INFO] |G| on sampled cells, 1/50/99 pct = {np.round(np.percentile(G_abs[sampled], [1, 50, 99]), 2)}; "
      f"{du:.2f} λ per uv cell")

# ---------------------------------------------------------------------------
# Output: five panel PDFs (matplotlib) + one tikzpicture that places them at 1:1 and draws the
# arrows and the maths along them (TikZ, paper fonts). The picture is exactly \textwidth wide
# (iopjournal: 153 mm), so nothing is scaled and the font sizes below are the printed ones.
# ---------------------------------------------------------------------------
from matplotlib.ticker import MaxNLocator                      # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})   # TrueType fonts in the PDFs

TEXTWIDTH_IN = 6.02     # iopjournal \textwidth = 153 mm = 6.024 in (a hair less: no overfull box)
S_IN  = 1.10            # axes box of every panel
YLAB  = 0.40            # page left of the axes: y ticks + y label
RPAD  = 0.12            # page right of the axes (room for wide titles)
TITLE = 0.22            # page above the axes: title
XLAB, CB_GAP, CB_H, CBLAB = 0.30, 0.04, 0.07, 0.30   # below the axes: x label, gap, bar, bar labels
BELOW = XLAB + CB_GAP + CB_H + CBLAB
PW, PH = YLAB + S_IN + RPAD, BELOW + S_IN + TITLE      # panel page size [in]

MPC_X, MPC_Y = r"$x$ [Mpc]", r"$y$ [Mpc]"
PX_X, PX_Y = r"$x$ [px]", r"$y$ [px]"
U_L, V_L = r"$u$ [$\lambda$]", r"$v$ [$\lambda$]"
UNSAMPLED = "#e3e3e3"
img_ext = [0, L, 0, L]
CZ  = 24                                                       # calibrator zoom: ±24 px around pixel 64
czs = slice(N // 2 - CZ, N // 2 + CZ + 1)
cal_ext = [N // 2 - CZ - 0.5, N // 2 + CZ + 0.5] * 2          # pixel indices (pixel centres at integers)
MPC_TICKS = [0, 200, 400]
PX_TICKS  = [N // 2 - 20, N // 2, N // 2 + 20]                 # 44, 64 (phase centre), 84


def panel(name, data, title, cblabel, extent, xlabel, ylabel, frame, facecolor=None, ring=False,
          ticks=None, cbticks=None, **kw):
    """One panel page PW x PH in: image + axes + horizontal colour bar underneath, saved untrimmed."""
    fig = plt.figure(figsize=(PW, PH))
    ax = fig.add_axes([YLAB / PW, BELOW / PH, S_IN / PW, S_IN / PH])
    if facecolor:
        ax.set_facecolor(facecolor)
    im = ax.imshow(data, origin="lower", extent=extent, aspect="auto", **kw)
    ax.set_title(title, pad=3)
    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_ylabel(ylabel, labelpad=1)
    ax.tick_params(pad=1.5)
    if ticks is not None:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
    for sp in ax.spines.values():                              # coloured frame, as the overview
        sp.set_edgecolor(frame)
        sp.set_linewidth(0.9)
    if ring:                                                   # dashed ring, r = 5 px, at the calibrator
        ax.add_patch(Circle((N // 2, N // 2), 5, fill=False, ls=(0, (2, 1.5)), lw=0.6, ec=INK))
    cax = fig.add_axes([YLAB / PW, CBLAB / PH, S_IN / PW, CB_H / PH])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(cblabel, labelpad=1, fontsize=7)
    if cbticks is not None:
        cb.set_ticks(cbticks)
    else:
        cb.ax.xaxis.set_major_locator(MaxNLocator(4))
    cb.ax.tick_params(labelsize=6, pad=1, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)

    # nothing drawn may be cut off by the untrimmed page (tight bbox of the drawn artists, inches)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    ok = tb.x0 >= -1e-3 and tb.y0 >= -1e-3 and tb.x1 <= PW + 1e-3 and tb.y1 <= PH + 1e-3
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: drawn content [{tb.x0:.2f}, {tb.x1:.2f}] x "
          f"[{tb.y0:.2f}, {tb.y1:.2f}] in, inside the {PW:.2f} x {PH:.2f} in page")
    fig.savefig(OUT / f"{name}.pdf", dpi=600)                  # image rasterised at 600 dpi
    fig.savefig(OUT / f"{name}.png", dpi=300)                  # preview
    plt.close(fig)


# science row: one colour half-width for both panels (the dirty image has no mean: drop_dc)
r_sci = max(np.percentile(np.abs(Tb - Tb.mean()), 99.8), np.percentile(np.abs(dirty), 99.8))
panel("sky_panel_tb", Tb, r"21-cm sky $\delta T_{\mathrm{b}}$", r"$\delta T_{\mathrm{b}}$ [mK]",
      img_ext, MPC_X, MPC_Y, DATA_C, ticks=MPC_TICKS, cmap=SKY_CMAP,
      norm=TwoSlopeNorm(Tb.mean(), Tb.mean() - r_sci, Tb.mean() + r_sci), interpolation="nearest")
panel("sky_panel_dirty", dirty, "dirty image (uncalibrated)", r"$I_{\mathrm{obs}}$ [mK]", img_ext,
      MPC_X, MPC_Y, DATA_C, ticks=MPC_TICKS, cmap=SKY_CMAP, norm=TwoSlopeNorm(0, -r_sci, r_sci),
      interpolation="bicubic")
# centre: the one normalised uv map, |Ḡ| centred on unit gain (as calibrator.pdf)
panel("sky_panel_uv", np.ma.masked_where(~sampled[zs, zs], G_abs[zs, zs]),
      r"normalised uv map $\bar{G}(\mathbf{u})$", r"$|\bar{G}| = |\langle g_p g_q^{*}\rangle_t|$",
      uv_ext, U_L, V_L, INK, facecolor=UNSAMPLED, ticks=[-400, 0, 400],
      cbticks=[0.6, 0.8, 1.0, 1.4, 1.8], cmap=CAL_CMAP,
      norm=TwoSlopeNorm(1.0, 1 / 1.8, 1.8), interpolation="nearest")
# calibrator row, central 49 x 49 px, axes in pixels: a one-pixel source and its gain-corrupted beam
panel("sky_panel_calsky", cal_sky[czs, czs], "calibrator sky", r"$T_{\mathrm{cal}}$ [mK]", cal_ext,
      PX_X, PX_Y, G_C, ring=True, ticks=PX_TICKS, cmap=CAL_SEQ, vmin=0, vmax=cal_sky.max(),
      interpolation="nearest")
pk = dirty_cal.max()
panel("sky_panel_dirtycal", dirty_cal[czs, czs], "dirty calibrator image", r"$I_{\mathrm{cal}}$ [mK]",
      cal_ext, PX_X, PX_Y, G_C, ring=True, ticks=PX_TICKS, cmap=CAL_CMAP,
      norm=TwoSlopeNorm(0, -pk, pk), cbticks=[-0.3, 0, 0.3],
      interpolation="bicubic")

# ---------------------------------------------------------------------------
# TikZ: 2-1-2 layout in inches (x = y = 1in), panels at their natural size, arrows + maths
# ---------------------------------------------------------------------------
ROWGAP = 0.05
X_L, X_C, X_R = 0.0, (TEXTWIDTH_IN - PW) / 2, TEXTWIDTH_IN - PW     # panel page origins
Y_B, Y_T = 0.0, PH + ROWGAP
yc = lambda y0: y0 + BELOW + S_IN / 2                          # noqa: E731  axes centre of a page
Y_MID = (yc(Y_T) + yc(Y_B)) / 2
Y_C = Y_MID - BELOW - S_IN / 2                                 # centre panel: axes centred between rows
DY = 0.35                                                      # arrow ends above / below the uv centre
x_in0, x_in1 = X_L + YLAB + S_IN + 0.05, X_C + 0.02            # left gap: sky axes edge → uv page edge
x_out0, x_out1 = X_C + YLAB + S_IN + 0.05, X_R + 0.02          # right gap: uv axes edge → dirty page edge
H_IN = Y_T + PH
PANEL_DIR = "../Analysisimages"                                # relative to Radiocalibrationpaper/

nodes = [("sky_panel_tb", X_L, Y_T), ("sky_panel_calsky", X_L, Y_B), ("sky_panel_uv", X_C, Y_C),
         ("sky_panel_dirty", X_R, Y_T), ("sky_panel_dirtycal", X_R, Y_B)]
arrows = [  # (x0, y0, x1, y1, above, below)
    (x_in0, yc(Y_T), x_in1, Y_MID + DY, r"$\mathcal{F}[\delta T_{\mathrm{b}}]$", r"$\times\,\bar{G}(\mathbf{u})$"),
    (x_in0, yc(Y_B), x_in1, Y_MID - DY, r"$\mathcal{F}[T_{\mathrm{cal}}]$", r"$\times\,\bar{G}(\mathbf{u})$"),
    (x_out0, Y_MID + DY, x_out1, yc(Y_T), r"$\mathcal{F}^{-1}$", r"$=B_g\ast\delta T_{\mathrm{b}}$"),
    (x_out0, Y_MID - DY, x_out1, yc(Y_B), r"$\mathcal{F}^{-1}$", r"$=B_g\ast T_{\mathrm{cal}}$"),
]
lines = [
    "% Sky -> normalised uv map -> dirty image, for the 21-cm field (top) and the reference",
    "% calibrator (bottom). Generated by paperdraft/Analysisimages/make_sky_figure.py.",
    f"% Exactly {TEXTWIDTH_IN:.2f} in (= \\textwidth) wide, {H_IN:.2f} in tall: use at 1:1, do not scale.",
    "% Needs \\usepackage{tikz} and \\usetikzlibrary{arrows.meta} (already in the preamble).",
    r"\begin{tikzpicture}[x=1in, y=1in,",
    r"    arr/.style={-{Stealth[length=2.2mm, width=1.7mm]}, line width=0.9pt, black!80},",
    r"    lab/.style={midway, sloped, font=\small, text=black!85, inner sep=1.5pt}]",
]
for name, x, y in nodes:
    lines.append(f"  \\node[inner sep=0, anchor=south west] at ({x:.3f}, {y:.3f}) "
                 f"{{\\includegraphics{{{PANEL_DIR}/{name}.pdf}}}};")
for x0, y0, x1, y1, above, below in arrows:
    lines += [f"  \\draw[arr] ({x0:.3f}, {y0:.3f}) -- ({x1:.3f}, {y1:.3f})",
              f"    node[lab, above] {{{above}}}",
              f"    node[lab, below] {{{below}}};"]
lines.append(r"\end{tikzpicture}")
tikz = "\n".join(lines) + "\n"
(OUT / "sky_observation_tikz.tex").write_text(tikz)
assert X_R + PW <= TEXTWIDTH_IN + 1e-9 and min(x for _, x, _ in nodes) >= 0
print(f"[PASS] tikzpicture spans {X_R + PW:.3f} x {H_IN:.3f} in "
      f"({(X_R + PW) * 25.4:.1f} x {H_IN * 25.4:.1f} mm; \\textwidth = 153 mm)")
print(f"Saved {OUT / 'sky_observation_tikz.tex'} and the five sky_panel_*.pdf (+ .png previews)")

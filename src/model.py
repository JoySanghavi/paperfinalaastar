"""
falcon simulator nodes for two-stage calibration + power-spectrum inference (SKA-Low AA*).

Every class below is one node of the graph in config.yml (`_target_: model.<Class>`).
falcon calls `simulate_batch(batch_size, *parents)` with numpy arrays and stores every
node's numpy output per sample. Settings come from src/settings.py.

Stage 1 — gain calibration       q(z | V_ref)
    A known calibrator at the beam centre is observed; V_ref = G S_ref G† + N.
Stage 2 — science inference      q(pw | pk_cal)
    The 21-cm sky is observed through the same gains (x); each visibility is corrected with the
    estimated gains ĝ before gridding (x_cal), and the network sees the P(k) of that image (pk_cal).

Graph (config.yml node names; [observed] = conditioned on data/*.npy)

    z ──► gains ──────────────────────────────────────────────► V_ref          [observed]
                │                                                 (G S_ref G† + N)
                └──► stacked_uv ──┐
                                  ├──► tracked_uv ──► normed_tracked_uv ──┐
    pw ──► df ──► bt ──► image ──► uvimage ──┘                            ├──► x
           └──► pk_df              └──► noiseimage ──────────────────────┘    │
                                         (thermal noise, NOISE_STD / sqrt(n) per UV pixel)
                       (x, uvimage, stacked_uv, gains) ──► x_cal ──► obsx_cal ──► pk_cal  [observed]

    Optional dense science path (disabled in config.yml):
        uvimage ──► S_full;   gains + S_full ──► V_dense = G S_full G†

Random numbers: falcon runs every node in its own Ray actor, and each actor imports this module
(torch.manual_seed(42) in functionlistnew / here), so without reseeding every stochastic node would
draw the SAME numbers (checked on CPU and A100). The stochastic nodes take fresh_seed=True from
config.yml and reseed from OS entropy (func.fresh_seed); scripts keep the default and seed themselves.

Units: images in mK (brightness temperature); UV quantities are their ortho-FFTs.
"""

import torch

import functionlistnew as func
import settings

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===========================================================================
# Set-up (all numbers from settings.py)
# ===========================================================================
SCIENCE_FOREGROUND_FLUX = settings.SCIENCE_FOREGROUND_FLUX

padded  = torch.load(settings.PADDED_PATH, map_location=device, weights_only=True)
NANT    = func.nant_from_padded(padded)            # 46971 baselines → 307 antennas
N_UNCAL = len(settings.UNCAL_ANT)                  # uncalibrated antennas (z has 2 × this)
assert func.check_antenna_layout(settings.REF_ANT, settings.KNOWN_ANT, settings.UNCAL_ANT,
                                 settings.OFF_ANT) == NANT, \
    f"antenna layout in settings.py does not cover the {NANT} antennas of the padded tracks"

config = func.SimulationConfig(
    shape=settings.N_PIX,
    BoxSize=settings.BOX_SIZE,
    sigma=settings.CALIBRATOR_SIGMA,
    prefactor=settings.CALIBRATOR_FLUX,
    z=settings.REDSHIFT,
    nant=NANT,
    padded=padded,
    subsetindex=func.split_indices(padded.shape[0], settings.N_SUBSETS),
    device=device,
)

# Thermal noise in the pipeline's units (mK, ortho-FFT), for the whole observation:
#   settings.NOISE_STD   one 30 s integration, in settings.NOISE_UNIT ("mK" or "Jy" → converted here)
#   / sqrt(N_DAYS)       the 4 h track repeated on N_DAYS days: N_DAYS × the integrations per
#                        baseline / UV pixel (the nodes divide further by sqrt(n) of ONE track)
assert settings.NOISE_UNIT in ("mK", "Jy"), f"NOISE_UNIT={settings.NOISE_UNIT!r}, expected 'mK' or 'Jy'"
assert settings.N_DAYS > 0, f"N_DAYS={settings.N_DAYS} must be > 0"
NOISE_STD_30S = (settings.NOISE_STD if settings.NOISE_UNIT == "mK"
                 else func.jansky_to_mK(settings.NOISE_STD, "uv", config))
NOISE_STD = NOISE_STD_30S / settings.N_DAYS ** 0.5

# Simulators (built once per process)
density_sim = func.DensityField2D(config)
brightness  = func.BrightnessTemperature(config)
uv_maps     = func.UVMapGenerator(config)
sky_matrix  = func.SkyMatrixGenerator(padded, config.shape, NANT)
pk_measurer = func.PowerSpectrumMeasurer(
    shape=(config.shape, config.shape), BoxSize=config.BoxSize, device=device,
)

# UV-path normalisation: unit-gain UV maps = integrations per pixel (1, S, H, W), and the
# thermal-noise scale 1 / sqrt(n) (0 on unsampled pixels). n is symmetric under
# (u, v) → (-u, -v), so the scaled noise stays Hermitian.
UNIT_UV        = func.UnitUVMapGenerator(config)()
UV_COUNT       = UNIT_UV.real
UV_NOISE_SCALE = torch.where(UV_COUNT > 0, UV_COUNT.clamp(min=1e-30).rsqrt(),
                             torch.zeros_like(UV_COUNT))

# Unit-peak Gaussian at the beam centre: the calibrator shape (and optional science foreground)
BEAM_CENTRE_GAUSSIAN = func.gaussian_2d(size=config.shape, sigma=config.sigma, device=device)

# Stage-1 reference sky matrix S_ref (N, N), known and fixed: the calibrator image through
# the dense path. Computed here from settings, so it always matches the current set-up;
# scripts/gen_mock_data.py saves the same matrix to data/S_ref.npy for notebooks.
# (To calibrate on an external sky model instead, load it here.)
S_REF = sky_matrix(func.image_to_uv(settings.CALIBRATOR_FLUX * BEAM_CENTRE_GAUSSIAN[None]))[0]

# V_ref is stored on the antennas that are on only (settings.ON_ANT, sorted): the off rows / columns
# are always 0, and dropping them cuts the per-sample buffer (307² → 107² for the default layout).
ON_ANT   = torch.as_tensor(settings.ON_ANT, dtype=torch.long, device=device)
N_ON     = len(settings.ON_ANT)


class _NoiseNode:
    """
    Base of the nodes that draw thermal noise. noise_std: std of the complex noise on one visibility
    in mK units; None (falcon builds the nodes without arguments) = the module's NOISE_STD, read at
    call time. Pass 0.0 for a noise-free run without touching the module.
    fresh_seed: reseed this process's torch RNG from OS entropy (func.fresh_seed). config.yml sets it
    for falcon, where every node is its own Ray actor; scripts and tests keep the default (False)
    so their explicit seeds still give reproducible draws.
    """
    def __init__(self, noise_std=None, fresh_seed=False):
        self.noise_std = noise_std
        if fresh_seed:
            func.fresh_seed()

    @property
    def std(self):
        return NOISE_STD if self.noise_std is None else self.noise_std


def _tensor(x, dtype=None):
    return torch.tensor(x, device=device, dtype=dtype)


def _numpy(t):
    return t.detach().cpu().numpy()


# ===========================================================================
# Gains
# ===========================================================================

class GainsFromZ:
    """
    gains: z (B, 2 N_UNCAL), interleaved (r, θ) per uncalibrated antenna → (B, 2 NANT)
    interleaved antenna gains.

    Uncalibrated antennas get g = (1 + r) e^{iθ} (func.z_to_gains); the prior
    r ~ normal(0, settings.GAIN_R_STD), θ ~ uniform(-π, π) is set in config.yml.
    """
    def simulate_batch(self, batch_size, z):
        z = _tensor(z)
        assert z.size(1) == 2 * N_UNCAL, \
            f"z has {z.size(1)} params, expected 2*N_UNCAL = {2 * N_UNCAL}"
        return _numpy(func.z_to_gains(z))


class UVTracksFromGains:
    """
    stacked_uv: gain-weighted UV maps (B, S, H, W), Σ_track t · g_i conj(g_j) per pixel.

    The gains arrive from falcon as float64; they are cast to float32 (as in ReferenceVisFromGains)
    so the UV chain (stacked_uv → tracked_uv → normed_tracked_uv → x → x_cal) is complex64:
    half the buffer memory, and pk_cal is measured in float32 anyway (PkFromDirtyImage).
    """
    def simulate_batch(self, batch_size, gains):
        return _numpy(uv_maps(_tensor(gains, dtype=torch.float32)))


# ===========================================================================
# Science sky
# ===========================================================================

class DensityFromPw:
    """
    df: density contrast δ (B, H, W) float32 from pw = [log10(A), n1, n2, log10(k_break)].

    The power spectrum is evaluated from pw in its own precision (float64 from falcon); the field is
    returned as float32, so the sky chain (df → bt → image → uvimage) is float32 / complex64. The
    white-noise draw is float32 already, so the realisation is unchanged up to rounding.
    fresh_seed: as _NoiseNode (the white noise of δ is drawn from the global torch RNG).
    """
    def __init__(self, fresh_seed=False):
        if fresh_seed:
            func.fresh_seed()

    def simulate_batch(self, batch_size, pw):
        return _numpy(density_sim.sample_field(*func.pw_to_params(_tensor(pw))).float())


class BrightnessFromDensity:
    """bt: 21-cm brightness temperature (B, H, W) [mK]."""
    def simulate_batch(self, batch_size, df):
        return _numpy(brightness(_tensor(df)))


class PkFromDensity:
    """pk_df: azimuthally averaged P(k) of δ, (B, n_bins) — diagnostic, not used by estimators."""
    def simulate_batch(self, batch_size, df):
        _, pk_mean, _ = pk_measurer(_tensor(df))
        return _numpy(pk_mean)


class SkyImageFromBrightness:
    """image: science sky (B, H, W) [mK] = bt + SCIENCE_FOREGROUND_FLUX × beam-centre Gaussian."""
    def simulate_batch(self, batch_size, bt):
        bt = _tensor(bt)
        foreground = BEAM_CENTRE_GAUSSIAN.unsqueeze(0).expand_as(bt)
        return _numpy(bt + SCIENCE_FOREGROUND_FLUX * foreground)


class UVSkyFromImage:
    """uvimage: Fourier sky (B, H, W) complex, FFT order, phase centre = beam centre."""
    def simulate_batch(self, batch_size, image):
        return _numpy(func.image_to_uv(_tensor(image)))


# ===========================================================================
# Science observation (UV-map path)
# ===========================================================================

class TrackedUVFromSky:
    """tracked_uv: gain-weighted sampled sky (B, S, H, W) = stacked_uv × uvimage."""
    def simulate_batch(self, batch_size, uvimage, stacked_uv):
        return _numpy(func.apply_uv_sampling(_tensor(stacked_uv), _tensor(uvimage)))


class NormalisedUV:
    """normed_tracked_uv: tracked_uv / integrations per pixel (mean over integrations); 0 unsampled."""
    def simulate_batch(self, batch_size, tracked_uv):
        normed = _tensor(tracked_uv) / UNIT_UV
        return _numpy(normed.nan_to_num(nan=0.0))


class ThermalNoiseUV(_NoiseNode):
    """
    noiseimage: gain-independent thermal noise on the normalised UV map, (B, S, H, W) complex.

    fft2 (ortho) of real white noise → N(-u, -v) = N*(u, v), E|N|² = 1 per pixel, so iFFT2(N)
    is real; scaled by noise std / sqrt(n) (n = integrations per pixel), independent per
    subset. `uvimage` only sets the batch size. ThermalNoiseUV(noise_std=0.0): noise-free.
    """
    def simulate_batch(self, batch_size, uvimage):
        white = torch.randn((len(uvimage), *UV_NOISE_SCALE.shape[1:]), device=device)
        return _numpy(torch.fft.fft2(white, norm="ortho") * (self.std * UV_NOISE_SCALE))


class VisibilitiesWithNoise:
    """x: observed normalised UV map (B, S, H, W) = normed_tracked_uv + noiseimage."""
    def simulate_batch(self, batch_size, normed_tracked_uv, noiseimage):
        return _numpy(_tensor(normed_tracked_uv) + _tensor(noiseimage))


def _interleave(g):
    """(B, N) complex → (B, 2 N) interleaved real: the gains format of uv_maps / baseline_gains."""
    return torch.view_as_real(g.contiguous()).reshape(len(g), -1)


def _inverse_gains(g):
    """1 / g per antenna, (B, N) complex; 0 where g = 0 (off antennas)."""
    on = g.abs() > 0
    return torch.where(on, 1 / torch.where(on, g, torch.ones_like(g)), torch.zeros_like(g))


class CalibratedUV(_NoiseNode):
    """
    x_cal: x with EVERY VISIBILITY corrected by the estimated gains before gridding, (B, S, H, W) complex.

    As for real data: each visibility V_k = g_a g_b* Ĩ(u) + n_k of every frame is divided by ĝ_a ĝ_b*,
    then gridded (conjugate at −u) and divided by the integrations per pixel n(u) (uniform weighting):

        x_cal = (1/n) Σ_k w_k V_k,   w_k = 1 / (ĝ_a ĝ_b*)

    x keeps only Σ_k n_k per pixel, so x_cal follows from x up to the part of the corrected noise that
    x does not determine (baselines landing in one pixel get different w_k):

        x_cal = Ĩ uv(g/ĝ)/n  +  β (x − Ĩ uv(g)/n)  +  sqrt(resvar) ε
        β = uv(1/ĝ)/n,   resvar = std²/n² · (uv_sq(1/ĝ) − |uv(1/ĝ)|²/n)

    uv = uv_maps: Σ_track t · (gain product) per pixel; uv_sq: mode "square", Σ_track t · |gain product|².
    Ĩ uv(g)/n is the signal in x (from the stacked_uv parent), so x − Ĩ uv(g)/n is x's noise.
    ε = fft2(real white noise, ortho): Hermitian, E|ε|² = 1. This reproduces the joint statistics of the
    explicit per-frame observation (observe_per_frame): Var = std² uv_sq(1/ĝ)/n² and covariance with
    x's noise std² uv(1/ĝ)/n² (|ρ|² ≈ 0.77 on average for the AA* tracks). std = NOISE_STD as in x; N_DAYS
    cancels (every map scales with N_DAYS). Unsampled pixels → 0; off antennas (g = ĝ = 0) add nothing.
    With ĝ = g the signal term is exactly Ĩ on the sampled pixels.

    ĝ = func.batch_gain_estimate of the batch's gains (mean amplitude × circular-mean phase, (1, 2 NANT);
    a complex mean would shrink when the phases scatter), or `fixed_gains` if given (e.g. the true gains).
    Calibrating each sample with its OWN gains would cancel them exactly; the batch estimate (≈ the
    stage-1 posterior mean once z comes from the proposal) leaves a residual g / ĝ per sample. Set
    sample_chunk_size in config.yml so batches are large. The old pixel-level calibration
    x / [uv(ĝ)/n] is PixelCalibratedUV.
    """
    CHUNK = 128          # samples per uv_maps call: (B, 23486 baselines, 52 steps) complex intermediates

    def __init__(self, fixed_gains=None, noise_std=None, fresh_seed=False):
        super().__init__(noise_std, fresh_seed)
        self.fixed_gains = (None if fixed_gains is None
                            else _tensor(fixed_gains, dtype=torch.float32).reshape(1, -1))

    def simulate_batch(self, batch_size, x, uvimage, stacked_uv, gains):
        g = _tensor(gains, dtype=torch.float32)
        g_hat = func.batch_gain_estimate(g) if self.fixed_gains is None else self.fixed_gains
        inv = _inverse_gains(func.gains_to_complex(g_hat))                       # (1, N)    1/ĝ
        ratio = _interleave(func.gains_to_complex(g) * inv)                      # (B, 2N)   g/ĝ
        W_ratio = torch.cat([uv_maps(ratio[i:i + self.CHUNK]) for i in range(0, len(ratio), self.CHUNK)])
        W_inv = uv_maps(_interleave(inv))                                        # (1, S, H, W)
        W_sq = uv_maps(_interleave(inv), mode="square").real
        sampled = UV_COUNT > 0
        n = UV_COUNT.clamp(min=1e-30)
        sky = _tensor(uvimage).unsqueeze(1)                                      # (B, 1, H, W)
        x = _tensor(x)
        noise_x = x - _tensor(stacked_uv) / n * sky                              # x's noise
        resvar = (self.std ** 2 / n ** 2 * (W_sq - W_inv.abs() ** 2 / n)).clamp(min=0)
        eps = torch.fft.fft2(torch.randn(x.shape, device=device), norm="ortho")
        x_cal = W_ratio / n * sky + W_inv / n * noise_x + resvar.sqrt() * eps
        return _numpy(torch.where(sampled, x_cal, torch.zeros_like(x_cal)).to(x.dtype))


class PixelCalibratedUV:
    """
    Old x_cal (up to run_19): the GRIDDED x divided by the normalised UV map of ĝ, x / [uv(ĝ)/n]
    (func.calibrate_uv), (B, S, H, W) complex; unsampled pixels → 0. The baselines in a pixel are summed
    before calibration, so the signal keeps uv(g)/uv(ĝ) (a ratio of pixel sums) and the noise is
    amplified by 1/|uv(ĝ)/n| where the gain phases in a pixel partly cancel (~20 % more noise variance
    on average than CalibratedUV, up to ~5× in single pixels). Kept for comparisons (fisher, notebooks).
    """
    def __init__(self, fixed_gains=None):
        self.fixed_gains = None if fixed_gains is None else _tensor(fixed_gains).reshape(1, -1)

    def simulate_batch(self, batch_size, x, gains):
        g = _tensor(gains)
        g_hat = func.batch_gain_estimate(g) if self.fixed_gains is None else self.fixed_gains.to(g)
        x = _tensor(x)
        model_uv = (uv_maps(g_hat) / UNIT_UV).to(x.dtype)           # (1, S, H, W), keep x's precision
        return _numpy(func.calibrate_uv(x, model_uv))


def observe_per_frame(uvimage, gains, g_hat=None, noise_std=None, generator=None):
    """
    Explicit observation, one 30 s frame at a time: the mock observation (scripts/gen_mock_data.py) and
    the reference the closed forms of x (NormalisedUV + ThermalNoiseUV) and x_cal (CalibratedUV) are
    tested against.

    For every baseline (a, b) between antennas that are on and every frame f of its track (padded,
    t = frames per pixel segment):
        V = g_a g_b* Ĩ(u_f) + n,   n ~ CN(0, std²) drawn independently per visibility and frame,
    gridded at u_f (and conjugated at −u_f; DC dropped as in the UV maps), then per pixel
        x = Σ V / n(u),     x_cal = Σ V / (ĝ_a ĝ_b*) / n(u)     (each visibility corrected, then gridded).
    std = NOISE_STD by default: the N_DAYS repeats of a frame have the same signal and weight, so their
    mean is one draw of std NOISE_STD_30S / sqrt(N_DAYS) = NOISE_STD per frame of the one-day track.

    uvimage (1, H, W) complex, FFT order; gains, g_hat (1, 2 NANT) interleaved (g_hat None → no x_cal).
    generator: torch.Generator (CPU) for the noise, so the global RNG is not touched.
    Returns numpy complex64 (1, S, H, W): x, x_cal (None without g_hat), noise-free x, and the
    integrations per pixel (1, S, H, W) float64 (equal to UV_COUNT).
    """
    std = NOISE_STD if noise_std is None else noise_std
    H = config.shape
    sky = _tensor(uvimage).reshape(-1).to(torch.complex128)
    g64 = _tensor(gains, dtype=torch.float64).reshape(1, -1)
    bg = func.baseline_gains(g64)[0]                                                    # g_a g_b*
    w = None
    if g_hat is not None:
        inv = _inverse_gains(func.gains_to_complex(_tensor(g_hat, dtype=torch.float64).reshape(1, -1)))
        w = func.baseline_gains(_interleave(inv))[0]                                    # 1/(ĝ_a ĝ_b*)
    on = func.baseline_gains(func.unit_gains(device).double())[0].abs() > 0
    xs, ys, ts = padded[:, 0].long(), padded[:, 1].long(), padded[:, 2].long()
    L, T = padded.shape[2], int(ts.sum(1).max())
    out = {"x": [], "x_cal": [], "x_nf": [], "count": []}
    for subset in config.subsetindex:
        b = subset.to(device)[on[subset.to(device)]]
        frame = torch.arange(T, device=device).expand(len(b), T).contiguous()
        seg = torch.searchsorted(ts[b].cumsum(1).contiguous(), frame, right=True)      # segment of frame f
        valid = seg < L
        seg = seg.clamp(max=L - 1)
        px, py = xs[b].gather(1, seg), ys[b].gather(1, seg)
        valid &= (px != 0) | (py != 0)
        cells = torch.cat([(py * H + px)[valid], (((-py) % H) * H + (-px) % H)[valid]])
        k = b[:, None].expand(-1, T)[valid]                                             # baseline of each V
        n_vis = len(k)
        noise = std / 2 ** 0.5 * torch.complex(torch.randn(n_vis, generator=generator, dtype=torch.float64),
                                               torch.randn(n_vis, generator=generator, dtype=torch.float64))
        signal = bg[k] * sky[cells[:n_vis]]
        V = signal + noise.to(device)
        count = torch.zeros(H * H, dtype=torch.float64, device=device).index_add_(
            0, cells, torch.ones(len(cells), dtype=torch.float64, device=device))

        def mean(v):
            acc = torch.zeros(H * H, dtype=torch.complex128, device=device).index_add_(0, cells, torch.cat([v, v.conj()]))
            return torch.where(count > 0, acc / count.clamp(min=1), torch.zeros_like(acc)).reshape(H, H)

        out["x"].append(mean(V))
        out["x_nf"].append(mean(signal))
        out["count"].append(count.reshape(H, H))
        if w is not None:
            out["x_cal"].append(mean(V * w[k]))
    as_np = lambda l: _numpy(torch.stack(l)[None].to(torch.complex64)) if l else None
    return as_np(out["x"]), as_np(out["x_cal"]), as_np(out["x_nf"]), _numpy(torch.stack(out["count"])[None])


class DirtyImageFromUV:
    """
    obsx / obsx_cal: image of x / x_cal, (B, S, H, W) real [mK], pixel-aligned with `image`.

    x is Hermitian (UV maps gridded with conjugates + Hermitian noise; x_cal too, since the
    calibration map is point-symmetric), so the imaginary part
    is FFT round-off (~1e-7 of the real part) and is dropped: half the memory.
    """
    def simulate_batch(self, batch_size, x):
        return _numpy(func.uv_to_image(_tensor(x)).real)


class PkFromDirtyImage:
    """pk_obs / pk_cal: azimuthally averaged P(k) of each subset's image (obsx / obsx_cal), (B, S, n_bins)."""
    def simulate_batch(self, batch_size, obsx):
        obsx = _tensor(obsx, dtype=torch.float32)
        B, S, H, W = obsx.shape
        _, pk_mean, _ = pk_measurer(obsx.reshape(B * S, H, W))
        return _numpy(pk_mean.reshape(B, S, -1))


# ===========================================================================
# Calibration observation (dense path)
# ===========================================================================

class ReferenceVisFromGains(_NoiseNode):
    """
    V_ref: reference visibilities (B, N_ON, N_ON) = G S_ref G† + NOISE_STD · N on the antennas that
    are on (settings.ON_ANT, sorted by antenna index): V_ref[a, b] is baseline (ON_ANT[a], ON_ANT[b]).

    V[i, j] = g_i S_ref[i, j] conj(g_j) (outer product, no (B, N, N) gain matrices needed);
    N is Hermitian with std 1 / sqrt(n_ij), zero on unobserved baselines and the diagonal.
    Baselines with an off antenna carry no signal and no noise, so dropping them loses nothing.
    The full (B, N, N) matrix is formed first and then restricted to the on block, so the values
    are bit-identical to the full-matrix version (slicing before the product changes the float32
    rounding by 1 ulp: torch picks a different complex-multiply kernel for the smaller shape).
    ReferenceVisFromGains(noise_std=0.0): noise-free.
    """
    def simulate_batch(self, batch_size, gains):
        g = func.gains_to_complex(_tensor(gains, dtype=torch.float32))            # (B, N)
        V_ref = g[:, :, None] * S_REF[None] * g.conj()[:, None, :]
        V_ref = V_ref + self.std * sky_matrix.noise(len(g))
        return _numpy(V_ref[:, ON_ANT][:, :, ON_ANT])                           # (B, N_ON, N_ON)


class SkyMatrixFromUVSky:
    """S_full: science sky matrix (B, N, N), each baseline averaged over its track."""
    def simulate_batch(self, batch_size, uvimage):
        return _numpy(sky_matrix(_tensor(uvimage, dtype=torch.complex64)))


class DenseVisFromGains:
    """V_dense: science visibilities (B, N, N) = G S G† (noise-free)."""
    def simulate_batch(self, batch_size, gains, S):
        gains = _tensor(gains, dtype=torch.float32)
        S     = _tensor(S, dtype=torch.complex64)
        return _numpy(func.visibilities_from_gains(gains, S))

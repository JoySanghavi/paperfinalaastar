"""
Embedding networks for the two-stage inference (config.yml `embedding._target_`).

"Reference row" = the rows r ∈ settings.REF_ANT of V_ref, i.e. the baselines (r, j) with a
reference antenna (g_r = 1). The class names say "first row": the default reference is antenna 0.

  Stage 1  q(z  | V_ref)
      VRefFirstRowEmbedding   [Re, Im] of the observed reference row of V_ref,
                              uncalibrated antennas j only
      VRefUpperTriEmbedding   [Re, Im] of every observed baseline (strict upper triangle)
      VRefPolarEmbedding      reference row as polar features per antenna: [|v|, cos arg v, sin arg v] (run_09)
      VRefAmpPhaseEmbedding   reference row as [|v|, arg v] per antenna, affine in z (current),
                              normalised with frozen constants (data/vref_norm.npz)
  Stage 2  q(pw | pk_cal)  (current)  /  q(pw | pk_obs, V_ref)  (run_01-run_08)
      PkEmbedding             MLP(log10 P(k)) of the calibrated image, no V_ref; log10 P(k)
                              normalised per bin with frozen constants (data/pk_cal_norm.npz)

Frozen normalisation: (x - mu) / sd with mu, sd computed ONCE from prior-predictive simulations
by scripts/gen_mock_data.py, the same for every simulation and the observation (absolute levels
such as log A and the gain amplitudes are kept; nothing is per sample or updated in training).
      PkVRefEmbedding         MLP(log10 P(k)) + [Re, Im] of the V_ref reference row
      PkVRefUpperEmbedding    MLP(log10 P(k)) + [Re, Im] of every observed baseline
      ImageVRefEmbedding      CNN(obsx)       + [Re, Im] of the V_ref reference row

Observed baselines are those between antennas that are on: baselines with an off antenna
(settings.OFF_ANT) carry no signal and no noise (functionlistnew.SkyMatrixGenerator). V_ref is
stored on the on antennas only, (B, N_ON, N_ON) with rows / columns settings.ON_ANT (sorted by
antenna index); antenna indices are mapped to positions with functionlistnew.on_positions.

Identifiability (AA*, 128 px, 512 Mpc): with S_ref known, V_ref[r, j] = conj(g_j) S_ref[r, j]
gives every gain that shares an observed baseline with the reference antenna. With the default
layout (reference 0, uncalibrated 1-106, off 107-306) all 106 uncalibrated antennas have one. For
larger uncalibrated sets this can fail (uncalibrated 1-206: antennas 201-206 have no such
baseline); the upper-triangle variants reach every antenna connected to a reference or known
antenna through observed baselines between antennas that are on.

VRefFirstRowEmbedding keeps only the baselines to the uncalibrated antennas. Baselines to known
antennas (g = 1) are S_ref[r, j] in every simulation and carry no information on z. History:
in output/run_01 (old layout with 200 known antennas) their float32 values differed by ~1e-9
between CPU and GPU; the Gaussian estimator whitens each feature by its training std, so a
constant feature turned that rounding into a ~50σ input at an observation made on the other
device (z posterior uncorrelated with the truth).

Entries that are always zero (unobserved and off baselines in V_ref, empty k-bins in pk_obs)
are removed by MaskedFlatten, using a non-zero test on the first batch seen.
"""

import numpy as np
import torch
import torch.nn as nn

import functionlistnew as func
import settings

# Fresh seed per process, not manual_seed(42): this module is imported by the z and pw estimator actors,
# whose prior draws, proposals and network initialisation must not share a random stream with each
# other or with the simulator actors. Scripts that need reproducible draws seed after importing.
func.fresh_seed()
device = "cuda" if torch.cuda.is_available() else "cpu"


def _to_tensor(x, dtype):
    return torch.as_tensor(x, dtype=dtype, device=device)


def load_norm(name):
    """
    Frozen input normalisation (mu, sd) float64 tensors from data/<name>, written once by
    scripts/gen_mock_data.py from prior-predictive simulations. The same affine map
    (x - mu) / sd is applied to every simulation and to the observation, so absolute levels
    (log A, gain amplitudes) are kept; nothing is estimated per sample or updated in training.
    """
    path = settings.DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python scripts/gen_mock_data.py`")
    with np.load(path) as f:
        return (torch.as_tensor(f["mu"], dtype=torch.float64).reshape(-1),
                torch.as_tensor(f["sd"], dtype=torch.float64).reshape(-1))


# ===========================================================================
# Shared building blocks
# ===========================================================================

class MaskedFlatten(nn.Module):
    """
    Flatten (B, ...) → (B, n_kept), keeping only positions that are non-zero somewhere in the
    first batch seen (structural zeros are dropped).

    The mask is not saved in the state dict (persistent=False): it is rebuilt from the first
    batch after loading, so checkpoints load cleanly into a fresh module.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("indices", None, persistent=False)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        if self.indices is None:
            self.indices = (x != 0).any(dim=0).nonzero().squeeze(1)   # (n_kept,)
        return x[:, self.indices]


class VRefRow(nn.Module):
    """
    Observed reference row of V_ref: V[:, r, j] for r in settings.REF_ANT, (B, N_ON, N_ON) complex
    (rows / columns settings.ON_ANT) → (B, M) complex. Antenna indices → positions via
    func.on_positions, so any layout works.

    uncal_only: keep only the uncalibrated antennas j (settings.UNCAL_ANT) instead of every
    non-reference antenna j.
    """
    def __init__(self, uncal_only=False):
        super().__init__()
        self.uncal_only = uncal_only
        self.flat = MaskedFlatten()

    def forward(self, V_ref):
        V = _to_tensor(V_ref, torch.complex64)
        rows = _to_tensor(func.on_positions(settings.REF_ANT), torch.long)
        if self.uncal_only:
            cols = _to_tensor(func.on_positions(settings.UNCAL_ANT), torch.long)
        else:
            cols = torch.arange(V.shape[-1], device=V.device)
            cols = cols[~torch.isin(cols, rows)]
        return self.flat(V[:, rows][:, :, cols])


class VRefUpper(nn.Module):
    """
    Observed strict upper triangle of V_ref: (B, N_ON, N_ON) complex → (B, M) complex.

    V_ref is Hermitian, so i < j holds every baseline once; the diagonal is excluded.
    """
    def __init__(self):
        super().__init__()
        self.flat = MaskedFlatten()

    def forward(self, V_ref):
        V = _to_tensor(V_ref, torch.complex64)
        iu, ju = torch.triu_indices(V.shape[-2], V.shape[-1], offset=1, device=V.device)
        return self.flat(V[:, iu, ju])


def reim_features(row):
    """
    (B, M) complex → (B, 2M) float32: [Re v, Im v] (all real parts, then all imaginary parts).
    The same values as VRefFirstRowEmbedding (Stage 1), in float32 to match the encoded observation.
    """
    return torch.cat([row.real, row.imag], dim=-1).float()


# Kept for reference; Stage 2 uses reim_features (to revisit: the + 1e-10 clamp and the / 10).
# def polar_features(row):
#     """
#     (B, M) complex → (B, 3M) real, all ~O(1): [log|v| / 10, cos(arg v), sin(arg v)].
#
#     The log-magnitude keeps absolute amplitude information (needed to infer A after gain
#     marginalisation); BatchNorm was discarding this and causing a flat A posterior.
#     """
#     angle = torch.angle(row)
#     return torch.cat([
#         torch.log(torch.abs(row) + 1e-10) / 10.0,
#         torch.cos(angle),
#         torch.sin(angle),
#     ], dim=-1).float()


class _ObsVRefEmbedding(nn.Module):
    """Stage-2 base: encode(observation) concatenated with reim_features(V_ref baselines)."""
    def __init__(self):
        super().__init__()
        self.row = VRefRow()

    def encode(self, obs):
        raise NotImplementedError

    def forward(self, obs, V_ref):
        return torch.cat([self.encode(obs), reim_features(self.row(V_ref))], dim=-1)


# ===========================================================================
# Stage 1  —  q(z | V_ref)
# ===========================================================================

class VRefFirstRowEmbedding(nn.Module):
    """
    Input:  V_ref (B, N_ON, N_ON) complex
    Output: (B, 2M) float64 — [Re, Im] of V_ref[:, r, j] (r in settings.REF_ANT) on the M
            observed baselines to the uncalibrated antennas j (M = 106 for the default layout).
    """
    def __init__(self):
        super().__init__()
        self.row = VRefRow(uncal_only=True)

    def forward(self, V_ref):
        row = self.row(V_ref)
        return torch.cat([row.real, row.imag], dim=-1).double()


class VRefUpperTriEmbedding(VRefFirstRowEmbedding):
    """
    Input:  V_ref (B, N_ON, N_ON) complex
    Output: (B, 2M) float64 — [Re, Im] of the strict upper triangle of V_ref on the M
            observed baselines (5671 for the default layout: all pairs between antennas 0-106).
    """
    def __init__(self):
        super().__init__()
        self.row = VRefUpper()


class VRefPolarEmbedding(nn.Module):
    """
    Polar features of the observed reference row v_j = V_ref[r, j], no learnable parameters.

    With z = (r_j, θ_j) and g_j = (1 + r_j) e^{iθ_j}, v_j = S_ref conj(g_j): |v_j| is affine in r_j
    and arg v_j = -θ_j (+ the calibrator phase). The network learns both maps; S_ref is not used.
    No rescaling: falcon's Gaussian estimator whitens every input feature by its running mean/std.

    Input:  V_ref (B, N_ON, N_ON) complex
    Output: (B, 3M) float64 — [|v_j| (M), cos arg v_j (M), sin arg v_j (M)] over the M uncalibrated
            antennas j (M = 106 for the default layout).
    """
    def __init__(self):
        super().__init__()
        self.row = VRefRow(uncal_only=True)

    def forward(self, V_ref):
        row = self.row(V_ref).to(torch.complex128)
        ang = torch.angle(row)
        return torch.cat([row.abs(), torch.cos(ang), torch.sin(ang)], dim=-1)


class VRefAmpPhaseEmbedding(nn.Module):
    """
    Amplitude and raw phase of the observed reference row v_j = V_ref[r, j], no learnable parameters.

    v_j = S_ref conj(g_j) with g_j = (1 + r_j) e^{iθ_j}: |v_j| = |S_ref| (1 + r_j) and
    arg v_j = -θ_j + arg S_ref, so both blocks are affine in z (one feature per parameter) and the
    MLP only has to learn a near-identity map. S_ref is not used: the frozen normalisation below
    (data/vref_norm.npz) absorbs the |S_ref| scale and the arg S_ref offset.

    Why not cos/sin (VRefPolarEmbedding): θ then enters nonlinearly, and the 256-wide ReLU MLP of
    output/run_09 could not represent 212 such maps at once (θ posterior barely left the prior).

    The raw phase is only safe without wrap-around at ±π: it needs arg S_ref = 0 (calibrator at
    the phase centre, S_ref real) and θ inside (-π, π). With the prior normal(0, 0.5) |θ| > π is a 6.3σ event (run_11's
    normal(0, 1.0): 3.1σ, such prior draws alias by 2π). A uniform(-π, π) θ prior (output/run_08) would break it.

    Frozen normalisation: the features are returned as ([|v|, arg v] - mu) / sd, with mu, sd per
    feature from prior-predictive simulations (data/vref_norm.npz, scripts/gen_mock_data.py), so
    they are ~N(0, 1) under the prior. S_ref is not used. One affine map for every sample: the
    absolute gain amplitude and phase are kept. falcon's running whitening still acts on top.

    Input:  V_ref (B, N_ON, N_ON) complex
    Output: (B, 2M) float64 — normalised [|v_j| (M), arg v_j (M)] over the M uncalibrated antennas j
            (M = 106 for the default layout).
    """
    NORM_FILE = "vref_norm.npz"

    def __init__(self):
        super().__init__()
        self.row = VRefRow(uncal_only=True)
        mu, sd = load_norm(self.NORM_FILE)
        self.register_buffer("mu", mu, persistent=False)
        self.register_buffer("sd", sd, persistent=False)

    @staticmethod
    def raw_features(row):
        """(B, M) complex reference row → (B, 2M) float64 [|v|, arg v] (before normalisation)."""
        row = row.to(torch.complex128)
        return torch.cat([row.abs(), torch.angle(row)], dim=-1)

    def forward(self, V_ref):
        x = self.raw_features(self.row(V_ref))
        return (x - self.mu.to(x)) / self.sd.to(x)


# ===========================================================================
# Stage 2  —  q(pw | ·, V_ref)
# ===========================================================================

class PkVRefEmbedding(_ObsVRefEmbedding):
    """
    Inputs:  pk_obs (B, S, n_bins) real — P(k) of the dirty image obsx per UV subset
             V_ref  (B, N_ON, N_ON) complex
    Output:  (B, feat_dim + 2M) real
    """
    NORM_FILE = None    # stage-1-era pk_obs input: no frozen normalisation (PkEmbedding sets one)

    MLPS = ("layernorm", "linear_out")

    def __init__(self, hidden_dim=256, feat_dim=128, roundoff_rtol=1e-11, log_floor=1e-15,
                 mlp="layernorm"):
        """
        mlp: the network after the normalised log10 P(k).
          "layernorm"  (default; runs 01-16) Linear → GELU → LayerNorm → Linear → GELU.
          "linear_out" Linear → GELU → Linear → GELU → Linear: two hidden layers, no LayerNorm,
                       linear output. The LayerNorm removes each sample's overall level / scale of
                       the hidden vector, which works against log10 A (an overall shift of
                       log10 P(k)); the final GELU folds negative summaries into [-0.17, 0]. The
                       input is already normalised with frozen mu / sd.
        The default keeps the old network so saved runs still load their embedding.pth.
        """
        super().__init__()
        assert mlp in self.MLPS, f"mlp={mlp!r}, expected one of {self.MLPS}"
        self.roundoff_rtol = roundoff_rtol
        self.log_floor = log_floor
        self.flat = MaskedFlatten()                 # drops empty and no-data k-bins (zeroed below)
        if self.NORM_FILE is not None:
            # frozen per-(subset, bin) mean / std of log10 P(k), flattened to S * n_bins; NaN on bins
            # without data (never kept by MaskedFlatten)
            mu, sd = load_norm(self.NORM_FILE)
            self.register_buffer("mu", mu, persistent=False)
            self.register_buffer("sd", sd, persistent=False)
        else:
            self.mu = self.sd = None
        self._norm_checked = False
        if mlp == "layernorm":
            self.mlp = nn.Sequential(
                nn.LazyLinear(hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, feat_dim),
                nn.GELU(),
            )
        else:
            self.mlp = nn.Sequential(
                nn.LazyLinear(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, feat_dim),       # linear output: unconstrained summary
            )

    def encode(self, pk_obs):
        x = torch.nan_to_num(_to_tensor(pk_obs, torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        # Empty and no-data (FFT round-off only) bins → 0, so MaskedFlatten drops them
        x = func.drop_roundoff_bins(x, self.roundoff_rtol, fill=0.0)
        x = self.flat(x)                            # (B, n_kept)
        # log keeps amplitude relationships; the floor only guards log(0): in ABSOLUTE terms bins
        # with data measure >= ~1e-3 (minimum over 1024 prior draws with random gains),
        # far above log_floor = 1e-15, so clamp leaves every data value unchanged
        x = torch.log10(x.clamp(min=self.log_floor))
        if self.mu is not None:
            # frozen affine map per kept bin: (log10 P - mu) / sd, identical for every sample
            idx = self.flat.indices
            mu, sd = self.mu[idx].to(x), self.sd[idx].to(x)
            if not self._norm_checked:
                assert torch.isfinite(mu).all() and (sd > 0).all(), \
                    f"{self.NORM_FILE}: no statistics for some k-bins with data (re-run scripts/gen_mock_data.py)"
                self._norm_checked = True
            x = (x - mu) / sd
        return self.mlp(x)


class PkEmbedding(PkVRefEmbedding):
    """
    Input:   pk_cal (B, S, n_bins) real — P(k) of the calibrated image obsx_cal per UV subset
    Output:  (B, feat_dim) real — the P(k) encoder of PkVRefEmbedding, without V_ref

    log10 P(k) is normalised per (subset, bin) with frozen constants from prior-predictive
    simulations of pk_cal (data/pk_cal_norm.npz, scripts/gen_mock_data.py) before the MLP.
    """
    NORM_FILE = "pk_cal_norm.npz"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        del self.row

    def forward(self, pk):
        return self.encode(pk)


class PkVRefUpperEmbedding(PkVRefEmbedding):
    """As PkVRefEmbedding, with [Re, Im] of V_ref from every observed baseline."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.row = VRefUpper()


class ImageVRefEmbedding(_ObsVRefEmbedding):
    """
    Inputs:  obsx  (B, S, H, W) real [mK] — dirty images (Hermitian UV maps → real)
             V_ref (B, N_ON, N_ON) complex
    Output:  (B, cnn_features + 2M) real
    """
    def __init__(self, backbone: str = "resnet50d"):
        super().__init__()
        import timm
        self.encoder = timm.create_model(backbone, pretrained=True, in_chans=2, num_classes=0)
        self.T0 = func.mean_brightness_temperature(settings.REDSHIFT, settings.HUBBLE_H, settings.OMEGA_B,
                                                   settings.OMEGA_M, settings.HELIUM_Y)

    def encode(self, obsx):
        inp = _to_tensor(obsx, torch.float32) / self.T0            # in units of the mean Tb T0 (26.60 mK)
        return self.encoder(inp).flatten(1)

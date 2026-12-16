"""
Gain parameterisations of past and present runs: read any run's z samples as gains.

The meaning of z changed between runs. The format is read from the z priors in a run's own
config.yml (output/<run>/config.yml), so posterior samples are always converted the way that
run was trained:

  format       z priors (per uncalibrated antenna)          gain g                       runs
  -----------  -------------------------------------------  ---------------------------  ------------
  square       uniform(-1, 1), uniform(-1, 1)  (Re, Im)     g = 1 + z_Re + i z_Im        run_01-run_06
  polar_warp   normal(0, 1),   normal(0, 1)    (latents)    radial warp, |g| = 0.5 +     run_07
                                                            Beta(5, 5), arg g = arg z
  r_theta      normal(0, σ),   uniform(-π, π)  (r, θ)       g = (1 + r) e^{iθ}           run_08
  r_theta_normal  normal(0, σ_r), normal(0, σ_θ)  (r, θ)    g = (1 + r) e^{iθ}           run_09 on

Only r_theta_normal is used by the pipeline (functionlistnew.z_to_gains; the same map as r_theta,
only the θ prior differs). The polar_warp converter is a
read-only legacy copy of the run_07 map, kept here so run_07 can still be plotted.

The truth in data/ (settings.true_z) is in the CURRENT format only: compare a run with it only
when detect_format(run) == detect_format(current config.yml).
"""

import math

import numpy as np
import torch

FORMATS = {
    "square":     "z = (Re, Im) of g - 1 per antenna, uniform(-1, 1) each; g = 1 + z",
    "polar_warp": "z = 2-D latent per antenna, N(0, I); g = |g| e^{i arg z}, "
                  "|g| = 0.5 + Beta(5, 5) by a radial warp of |z|",
    "r_theta":    "z = (r, θ) per antenna, r ~ normal(0, σ), θ ~ uniform(-π, π); g = (1 + r) e^{iθ}",
    "r_theta_normal": "z = (r, θ) per antenna, r ~ normal(0, σ_r), θ ~ normal(0, σ_θ); g = (1 + r) e^{iθ}",
}

# Axis labels of the two z entries of one antenna, per format
Z_LABELS = {
    "square":     ("Re(g-1)", "Im(g-1)"),
    "polar_warp": ("z_a", "z_b"),
    "r_theta":    ("r", "θ"),
    "r_theta_normal": ("r", "θ"),
}

# run_07's radial warp (formerly settings.GAIN_R_RANGE / GAIN_R_BETA)
_WARP_R_RANGE = (0.5, 1.5)
_WARP_BETA = (5.0, 5.0)


def _priors(run_config):
    return [(p[0], *map(float, p[1:])) for p in run_config["graph"]["z"]["simulator"]["priors"]]


def detect_format(run_config) -> str:
    """Format of z in a run, from its config dict (yaml.safe_load of the run's config.yml)."""
    pr = _priors(run_config)
    assert len(pr) % 2 == 0, f"odd number of z priors ({len(pr)})"
    if all(p == ("uniform", -1.0, 1.0) for p in pr):
        return "square"
    if all(p == ("normal", 0.0, 1.0) for p in pr):
        return "polar_warp"
    r, th = pr[0::2], pr[1::2]
    if not all(p[0] == "normal" and p[1] == 0.0 for p in r):
        raise ValueError(f"unknown z prior format: {sorted(set(pr))[:4]} ...")
    if all(p[0] == "uniform" and math.isclose(p[1], -math.pi) and math.isclose(p[2], math.pi) for p in th):
        return "r_theta"
    if all(p[0] == "normal" and p[1] == 0.0 for p in th):      # after polar_warp (all N(0, 1))
        return "r_theta_normal"
    raise ValueError(f"unknown z prior format: {sorted(set(pr))[:4]} ...")


def describe(run_config) -> str:
    """One line: format name + what z means."""
    fmt = detect_format(run_config)
    return f"{fmt}: {FORMATS[fmt]}"


def _warp_to_complex(w):
    """polar_warp: (B, n, 2) latents → (B, n) complex g (run_07's radial Beta transport map)."""
    from scipy.special import betaincinv
    (r_lo, r_hi), (a, b) = _WARP_R_RANGE, _WARP_BETA
    rho = np.hypot(w[..., 0], w[..., 1])
    u = np.clip(-np.expm1(-0.5 * rho ** 2), 1e-12, 1 - 1e-12)
    r = r_lo + (r_hi - r_lo) * betaincinv(a, b, u)
    phase = np.where(rho > 0, np.arctan2(w[..., 1], w[..., 0]), 0.0)
    return r * np.exp(1j * phase)


def z_to_complex_gains(fmt: str, z) -> np.ndarray:
    """
    z (B, 2 n) in format `fmt` → (B, n) complex128 gains of the n uncalibrated antennas
    (in the run's z order; reference / known / off antennas are not included).
    """
    z = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    w = z.astype(np.float64).reshape(len(z), -1, 2)
    if fmt == "square":
        return (1.0 + w[..., 0]) + 1j * w[..., 1]
    if fmt == "polar_warp":
        return _warp_to_complex(w)
    if fmt in ("r_theta", "r_theta_normal"):
        return (1.0 + w[..., 0]) * np.exp(1j * w[..., 1])
    raise ValueError(f"unknown format {fmt!r}; known: {list(FORMATS)}")


def current_format() -> str:
    """Format of the current config.yml (the one data/ and settings.true_z belong to)."""
    import yaml
    import settings
    return detect_format(yaml.safe_load(settings.CONFIG_PATH.read_text()))

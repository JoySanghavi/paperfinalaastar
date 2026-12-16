"""
Checks of the gain prior and of the gain formats of past runs (CPU, ~2 s).

z = (r, θ) per uncalibrated antenna, r ~ normal(0, GAIN_R_STD), θ ~ normal(0, GAIN_TH_STD)
→ g = (1 + r) e^{iθ} (functionlistnew.z_to_perturbation / perturbation_to_z, settings.sample_z_prior).
gain_formats reads z of every run (square, polar_warp, r_theta, r_theta_normal) as gains.

    python -m unittest tests.test_gain_prior -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import functionlistnew as func      # noqa: E402
import gain_formats                 # noqa: E402
import settings                     # noqa: E402

N_UNCAL = len(settings.UNCAL_ANT)


def wrap_theta(z):
    """z with every θ (odd columns) mapped into (-π, π]: θ and θ ± 2π are the same gain. With
    GAIN_TH_STD = 0.5, |θ| > π is 6.3σ (~3e-10 per phase; 0.17 % at run_11's 1.0)."""
    z = z.clone()
    z[:, 1::2] = torch.pi - torch.remainder(torch.pi - z[:, 1::2], 2 * torch.pi)
    return z


class TestGainPrior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(0)
        cls.z = settings.sample_z_prior(100, 2000, generator=gen).double()     # 2e5 antennas
        cls.p = func.z_to_perturbation(cls.z)
        g = cls.p.reshape(len(cls.p), -1, 2) + torch.tensor([1.0, 0.0], dtype=torch.float64)
        cls.g = torch.complex(g[..., 0], g[..., 1])

    def test_shape_dtype(self):
        self.assertEqual(self.p.shape, self.z.shape)
        self.assertEqual(self.p.dtype, torch.float64)
        self.assertTrue(torch.isfinite(self.p).all())

    def test_amplitude_and_phase(self):
        torch.testing.assert_close(self.g.abs(), 1 + self.z[:, 0::2])
        torch.testing.assert_close(self.g.angle(), wrap_theta(self.z)[:, 1::2])

    def test_round_trip(self):
        torch.testing.assert_close(func.perturbation_to_z(self.p), wrap_theta(self.z), rtol=0, atol=1e-12)
        torch.testing.assert_close(func.z_to_perturbation(func.perturbation_to_z(self.p)), self.p,
                                   rtol=0, atol=1e-12)

    def test_zero_is_unit_gain(self):
        z0 = torch.zeros(1, 2 * N_UNCAL, dtype=torch.float64)
        torch.testing.assert_close(func.z_to_gains(z0), func.unit_gains().double())

    def test_prior_draws(self):
        r, th = self.z[:, 0::2].flatten().numpy(), self.z[:, 1::2].flatten().numpy()
        self.assertGreater(stats.kstest(r, stats.norm(0, settings.GAIN_R_STD).cdf).pvalue, 1e-3)
        self.assertGreater(stats.kstest(th, stats.norm(0, settings.GAIN_TH_STD).cdf).pvalue, 1e-3)
        self.assertLess(abs(np.corrcoef(r, th)[0, 1]), 0.01)
        # no range checks on prior draws: only the true z (test_truth) must be inside them

    def test_truth(self):
        tz = settings.true_z(N_UNCAL)
        self.assertEqual(tz.shape, (1, 2 * N_UNCAL))
        gen = torch.Generator().manual_seed(settings.TRUE_Z_SEED)
        torch.testing.assert_close(tz, settings.sample_z_prior(N_UNCAL, 1, gen))
        r, th = tz[0, 0::2], tz[0, 1::2]
        self.assertTrue(bool((1 + r > 0).all()), "true amplitude 1 + r <= 0")      # |g| > 0
        self.assertTrue(bool(((th > -math.pi) & (th < math.pi)).all()), "true θ outside (-π, π)")
        settings.check_truth_inside_priors(tz[0].tolist())

    def test_gains_node_uses_map(self):
        import model
        z = settings.sample_z_prior(N_UNCAL, 3, torch.Generator().manual_seed(1)).double()
        out = torch.as_tensor(model.GainsFromZ().simulate_batch(3, z.numpy()))
        g = func.gains_to_complex(out.double())
        zz = z.reshape(3, -1, 2)
        torch.testing.assert_close(g[:, settings.UNCAL_ANT], (1 + zz[..., 0]) * torch.exp(1j * zz[..., 1]))
        torch.testing.assert_close(g[:, settings.REF_ANT], torch.ones(3, len(settings.REF_ANT), dtype=g.dtype))
        self.assertTrue(bool((g[:, settings.OFF_ANT] == 0).all()))


class TestGainFormats(unittest.TestCase):
    def _cfg(self, path):
        if not path.exists():
            self.skipTest(f"{path} not found")
        return yaml.safe_load(path.read_text())

    def test_detect_runs(self):
        self.assertEqual(gain_formats.detect_format(self._cfg(ROOT / "output/run_06/config.yml")), "square")
        self.assertEqual(gain_formats.detect_format(self._cfg(ROOT / "output/run_07/config.yml")), "polar_warp")

    def test_current_config(self):
        self.assertEqual(gain_formats.current_format(), "r_theta_normal")
        self.assertTrue(gain_formats.describe(self._cfg(settings.CONFIG_PATH)).startswith("r_theta_normal: "))

    def test_detect_r_theta_formats(self):
        r = ["normal", 0.0, 0.15]
        uni = {"graph": {"z": {"simulator": {"priors": [r, ["uniform", -math.pi, math.pi]] * 3}}}}
        nor = {"graph": {"z": {"simulator": {"priors": [r, ["normal", 0.0, 0.5]] * 3}}}}
        self.assertEqual(gain_formats.detect_format(uni), "r_theta")          # run_08
        self.assertEqual(gain_formats.detect_format(nor), "r_theta_normal")   # run_09 on
        self.assertEqual(gain_formats.detect_format(self._cfg(ROOT / "output/run_08/config.yml")), "r_theta")

    def test_unknown_format(self):
        cfg = {"graph": {"z": {"simulator": {"priors": [["uniform", 0.0, 2.0], ["normal", 0.0, 2.0]]}}}}
        with self.assertRaises(ValueError):
            gain_formats.detect_format(cfg)

    def test_converters(self):
        z = np.array([[0.1, -0.2, 0.0, 0.0]])
        np.testing.assert_allclose(gain_formats.z_to_complex_gains("square", z), [[1.1 - 0.2j, 1.0]])
        for fmt in ("r_theta", "r_theta_normal"):
            np.testing.assert_allclose(gain_formats.z_to_complex_gains(fmt, z), [[1.1 * np.exp(-0.2j), 1.0]])
        # the current format agrees with the pipeline map
        zt = settings.true_z(N_UNCAL).double()
        g = func.gains_to_complex(func.z_to_gains(zt))[:, settings.UNCAL_ANT].numpy()
        np.testing.assert_allclose(gain_formats.z_to_complex_gains("r_theta_normal", zt), g, rtol=1e-12)

    def test_polar_warp_legacy(self):
        # run_07 map: phase = arg z; |g| = 0.5 + Beta(5, 5) at the Rayleigh CDF of |z|
        w = np.array([[3.0, 4.0, 1e-9, 0.0, 1.1774100225154747, 0.0]])  # |z| = 5, ~0, Rayleigh median
        g = gain_formats.z_to_complex_gains("polar_warp", w)[0]
        np.testing.assert_allclose(np.angle(g[0]), np.arctan2(4, 3))
        self.assertGreater(abs(g[0]), 1.45)                      # far tail → near r_hi = 1.5
        self.assertLess(abs(g[1]), 0.55)                         # ρ → 0 → near r_lo = 0.5
        np.testing.assert_allclose(abs(g[2]), 1.0, atol=1e-9)    # median ↔ median (symmetric Beta)
        zs = np.random.default_rng(0).standard_normal((20000, 2))
        amp = np.abs(gain_formats.z_to_complex_gains("polar_warp", zs.reshape(1, -1))[0])
        self.assertGreater(stats.kstest(amp - 0.5, stats.beta(5, 5).cdf).pvalue, 1e-3)


if __name__ == "__main__":
    unittest.main()

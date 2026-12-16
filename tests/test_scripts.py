"""
Checks of scripts/ and of the data/ and output/ they belong to (~30 s). Run from the project root:

    python -m unittest discover -s tests -v

The scripts are run in this process with data/ and figures/ redirected to a temporary directory,
so nothing in the project is overwritten.

  TestMockData      scripts/gen_mock_data.py reproduces data/ exactly (on the device data/ was made on)
  TestPlotScripts   scripts/plot_pipeline.py: every value check passes;
                    scripts/plot_reference.py: the calibrator is seen on every observed baseline
  TestRun           a falcon run has its complete posterior samples, inside the priors of the run's
                    OWN config.yml (so any run works, whatever its priors or antenna layout). The run
                    is RUN_NAME below (a folder under output/ or a path); None = the latest run, i.e.
                    the folder under output/ whose config.yml was written most recently. The run
                    used is printed as "TestRun: using ...".
"""

import contextlib
import io
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib                   # noqa: E402
matplotlib.use("Agg")
import model                        # noqa: E402
import settings                     # noqa: E402

DATA = settings.DATA_DIR

# Training run checked by TestRun: a folder name under output/ (e.g. "my_run") or a path.
# None = the latest run: the folder under output/ whose config.yml (written by falcon at launch)
# is the newest.
RUN_NAME = None


def _select_run(run_name):
    """Run folder for run_name (name under output/ or a path); None → the latest run; None if there is none."""
    if run_name is not None:
        path = Path(run_name)
        return path if path.is_dir() else ROOT / "output" / run_name
    configs = sorted((ROOT / "output").glob("*/config.yml"), key=lambda p: p.stat().st_mtime)
    return configs[-1].parent if configs else None


RUN = _select_run(RUN_NAME)


@contextlib.contextmanager
def redirected(data_dir=None, figures_dir=None):
    """Point settings.DATA_DIR / FIGURES_DIR elsewhere; restore them (and model.NOISE_STD) afterwards."""
    old = settings.DATA_DIR, settings.FIGURES_DIR, model.NOISE_STD
    settings.DATA_DIR = Path(data_dir) if data_dir else settings.DATA_DIR
    settings.FIGURES_DIR = Path(figures_dir) if figures_dir else settings.FIGURES_DIR
    try:
        yield
    finally:
        settings.DATA_DIR, settings.FIGURES_DIR, model.NOISE_STD = old


def run_script(name, *args):
    """Run scripts/<name> as __main__ in this process; return what it printed."""
    path = ROOT / "scripts" / name
    argv, sys.argv = sys.argv, [str(path), *map(str, args)]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = argv
    return out.getvalue()


def same(a, b):
    if a.dtype.kind in "US":
        return np.array_equal(a, b)
    return np.allclose(a, b, rtol=1e-6, atol=0, equal_nan=True)


class TestMockData(unittest.TestCase):
    def test_gen_mock_data_reproduces_data(self):
        dev = str(np.load(DATA / "mock_device.npy")) if (DATA / "mock_device.npy").exists() else None
        if dev != torch.device(model.device).type:
            self.skipTest(f"data/ made on {dev}, this run on {model.device}: the seeded truth differs "
                          f"between CPU and GPU (see tests/test_devices.py)")
        with tempfile.TemporaryDirectory() as tmp, redirected(data_dir=tmp):
            run_script("gen_mock_data.py")
            made = sorted(Path(tmp).glob("*.npy"))
            self.assertEqual({f.name for f in made}, {f.name for f in DATA.glob("*.npy")})
            for f in made:
                with self.subTest(file=f.name):
                    self.assertTrue(same(np.load(f), np.load(DATA / f.name)), f"{f.name} differs from data/")

    def test_observed_files_match_config(self):
        graph = yaml.safe_load(settings.CONFIG_PATH.read_text())["graph"]
        shapes = {"pk_cal": (settings.N_SUBSETS, 50), "V_ref": (model.NANT, model.NANT)}
        for node, shape in shapes.items():
            with self.subTest(node=node):
                self.assertEqual(np.load(ROOT / graph[node]["observed"]).shape, shape)
        # every estimator's evidence is observed; stage 2 uses the calibrated P(k) only
        for name, node in graph.items():
            for ev in node.get("evidence", []):
                self.assertIn("observed", graph[ev], f"{name}: evidence {ev} has no observed file")
        self.assertEqual(graph["pw"]["evidence"], ["pk_cal"])


class TestPlotScripts(unittest.TestCase):
    def test_plot_pipeline_checks_pass(self):
        with tempfile.TemporaryDirectory() as tmp, redirected(figures_dir=tmp):
            out = run_script("plot_pipeline.py")
            figs = sorted(p.name for p in Path(tmp, "pipeline_plots").glob("*.png"))
        self.assertNotIn("[FAIL]", out, out)
        self.assertGreaterEqual(out.count("[PASS]"), 15, out)
        self.assertEqual(figs, ["01_science_sky.png", "02_uv_and_gains.png", "03_observed_sky.png", "04_reference.png"])

    def test_plot_reference_summary(self):
        import plot_reference
        s = plot_reference.summarize(plot_reference.reference_view())
        obs = model.sky_matrix.observed_matrix().cpu().numpy()       # on-on baselines only
        self.assertEqual(s["observed baselines"], int(np.triu(obs).sum()))
        usable = [v for k, v in s.items() if k.startswith("usable baselines")][0]
        self.assertEqual(usable, s["observed baselines"])            # a 0.3 px calibrator: flat |FFT|
        usable_row = [v for k, v in s.items() if k.startswith("usable reference-row")][0]
        self.assertEqual(usable_row, int(obs[settings.REF_ANT].sum()))
        self.assertAlmostEqual(s["sky peak"], settings.CALIBRATOR_FLUX, places=5)


@unittest.skipUnless(RUN is not None and (RUN / "config.yml").exists(),
                     f"no run to check (RUN_NAME = {RUN_NAME!r}, resolved to {RUN})")
class TestRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print(f"\nTestRun: using {RUN}", file=sys.stderr)
        cls.cfg = yaml.safe_load((RUN / "config.yml").read_text())        # the run's own config
        cls.files = sorted((RUN / "samples" / "posterior").glob("*.npz"))

    def _priors(self, node):
        """(lo, hi) per parameter: uniform → its bounds, normal → (-inf, inf)."""
        priors = self.cfg["graph"][node]["simulator"]["priors"]
        lo = np.array([float(p[1]) if p[0] == "uniform" else -np.inf for p in priors])
        hi = np.array([float(p[2]) if p[0] == "uniform" else np.inf for p in priors])
        assert all(p[0] in ("uniform", "normal") for p in priors), f"{node}: unsupported prior in {RUN.name}"
        return lo, hi

    def _require_samples(self):
        if not self.files:
            self.fail(f"{RUN.name} has no posterior samples in samples/posterior/ — training not finished?")

    def test_posterior_samples_complete(self):
        self._require_samples()
        n = self.cfg["sample"]["posterior"]["n"]
        self.assertEqual(len(self.files), n, f"{RUN.name}: {len(self.files)} posterior samples, its config asks for {n}")
        with np.load(self.files[0]) as d:
            for node in ("pw", "z"):
                with self.subTest(node=node):
                    self.assertEqual(d[node].shape, (len(self._priors(node)[0]),))

    def test_posterior_samples_inside_priors(self):
        self._require_samples()
        for node in ("pw", "z"):
            lo, hi = self._priors(node)
            s = np.stack([np.load(f)[node] for f in self.files])
            with self.subTest(node=node):
                self.assertTrue(np.all((s >= lo) & (s <= hi)), f"{RUN.name}: {node} samples outside its priors")
                self.assertTrue(np.all(np.isfinite(s)), f"{RUN.name}: non-finite {node} samples")

    def test_posterior_gain_amplitudes_positive(self):
        # (r, θ) runs (g = (1 + r) e^{iθ}): every sample must have |g| = 1 + r > 0
        import gain_formats
        fmt = gain_formats.detect_format(self.cfg)
        if fmt not in ("r_theta", "r_theta_normal"):
            self.skipTest(f"{RUN.name} uses the {fmt} gain format, not (r, θ)")
        self._require_samples()
        z = np.stack([np.load(f)["z"] for f in self.files])
        self.assertTrue(bool((1 + z[:, 0::2] > 0).all()), f"{RUN.name}: samples with 1 + r <= 0")


if __name__ == "__main__":
    unittest.main()

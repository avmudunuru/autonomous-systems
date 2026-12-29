"""Regression checks for the two editions and the saved experiments."""

import csv
import json
import unittest
from pathlib import Path
import tempfile

import numpy as np

from common.flight import ROOT, fly, pilot, weights
from common.policy import initialize
from v1.rewards import bonus, create
from v2.environment import Lab, Scenario, PRESETS
from evaluate import run_suite, summarize
from itertools import groupby


class RewardTests(unittest.TestCase):
    def test_waiting_never_earns_progress(self):
        s = np.zeros(8, dtype=np.float32)
        self.assertEqual(bonus("baseline", s, s), 0.0)
        self.assertEqual(bonus("hover", s, s), 1.0)
        self.assertLess(bonus("fixed", s, s), 0.0)
        tilted = s.copy()
        tilted[4] = 1
        self.assertGreater(bonus("fixed", tilted, s), 0.0)

    def test_only_reward_changes(self):
        a, b = create(), create("fixed")
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        prev = a.reset(seed=23)[0]
        np.testing.assert_allclose(prev, b.reset(seed=23)[0])
        for action in [1, 3, 2, 0] * 4:
            obs, score, d, t, _ = a.step(action)
            obs2, shaped, d2, t2, _ = b.step(action)
            self.assertEqual((d, t), (d2, t2))
            np.testing.assert_array_equal(obs, obs2)
            self.assertAlmostEqual(shaped - score, bonus("fixed", prev, obs))
            prev = obs

    def test_original_scores_reproducible(self):
        one = fly("v1", "fixed", 882)
        two = fly("v1", "fixed", 882, record=True)
        self.assertEqual(one, two["result"])
        self.assertAlmostEqual(two["frames"][-1][8], one["score"], places=3)
        self.assertNotEqual(one["score"], one["training_score"])

    def test_export_matches_pytorch(self):
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        e = create()
        self.addCleanup(e.close)
        model = PPO("MlpPolicy", e, device="cpu", n_steps=64)
        for v, name in [("v1", "baseline"), ("v1", "hover"), ("v2", "robust")]:
            initialize(model, weights(v, name))
            fast = pilot(v, name)
            obs = np.random.default_rng(7).normal(size=(128, 8)).astype("float32")
            obs[:, 6:] = 0
            expected = model.predict(obs, deterministic=True)[0]
            np.testing.assert_array_equal([fast(s) for s in obs], expected)


class FaultTests(unittest.TestCase):
    def test_v1_isolation(self):
        with self.assertRaises(ValueError):
            fly("v1", "baseline", 4, PRESETS["engine"])
        with self.assertRaises(ValueError):
            pilot("v1", "robust")
        with self.assertRaises(ValueError):
            pilot("v2", "hover")
        self.assertEqual(weights("v2", "observer"), weights("v1", "baseline"))

    def test_nominal_equivalence(self):
        for n in [13, 42, 81]:
            original = fly("v1", "baseline", n, record=True)
            adapted = fly("v2", "baseline", n, Scenario(), record=True)
            np.testing.assert_allclose(original["frames"], adapted["frames"], atol=1e-4)

    def test_fault_length_and_observer(self):
        cfg = Scenario(start=10, duration=18, sensor="speed")
        flight = fly("v2", "observer", 100, cfg, record=True)
        frames = flight["frames"]
        self.assertEqual(
            [i for i, f in enumerate(frames) if f[11]], list(range(10, 28))
        )
        readings = np.array(frames[10:28])
        self.assertAlmostEqual(np.ptp(readings[:, 13]), 0.0)
        self.assertGreater(np.ptp(readings[:, 3]), 0.01)
        self.assertLess(np.max(np.abs(readings[:, 15] - readings[:, 3])), 0.02)
        self.assertGreater(flight["result"]["observer_frames"], 0)

    def test_budget_exhaustion(self):
        env = Lab(Scenario(fuel=0.30))
        self.addCleanup(env.close)
        env.reset(seed=123)
        env.step(2)
        self.assertEqual(env.action_sent, 2)
        env.step(2)
        self.assertEqual(env.action_sent, 0)
        self.assertAlmostEqual(env.used, 0.30)
        env.reset(seed=55)
        self.assertEqual(env.used, 0.0)

    def test_engine_loses_power_at_requested_frame(self):
        a = Lab()
        b = Lab(Scenario(start=12, thrust=0.5))
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        a.reset(seed=123)
        b.reset(seed=123)
        for _ in range(12):
            np.testing.assert_array_equal(a.step(0)[0], b.step(0)[0])
        self.assertLess(b.step(2)[0][3], a.step(2)[0][3])
        self.assertAlmostEqual(b.used, 0.15)

    def test_bad_parameters(self):
        for bad in [
            dict(thrust=0.01),
            dict(sensor="other"),
            dict(duration=0),
            dict(gravity=0),
            dict(wind=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                Scenario(**bad)


class ReportTests(unittest.TestCase):
    def test_no_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "paired"
            shapes = {"nominal": None}
            report, _ = run_suite("v1", ["random", "baseline"], shapes, 7111, 2, folder)
            self.assertEqual([r["count"] for r in report], [2, 2])
            with self.assertRaises(FileExistsError):
                run_suite("v1", ["random"], shapes, 7111, 2, folder)

    def test_reference_reports_match_raw_csv(self):
        for name, expected in [("v1", 250), ("v2", 6000), ("repeat", 200)]:
            root = ROOT / "results" / name
            settings = json.loads((root / "experiment.json").read_text())
            with (root / "flights.csv").open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data), expected)
            if name == "v2":
                self.assertTrue(set(settings["scenarios"]).issubset(PRESETS))
            result = []
            for (case, key), rows in groupby(
                data, key=lambda r: (r["scenario"], r["controller"])
            ):
                rows = list(rows)
                start = settings["first_seed"]
                self.assertEqual(
                    [int(r["seed"]) for r in rows],
                    list(range(start, start + settings["trials"])),
                )
                for r in rows:
                    for k in [
                        "score",
                        "training_score",
                        "seconds",
                        "fuel",
                        "offset",
                        "contact_speed",
                    ]:
                        r[k] = float(r[k]) if r[k] else None
                    for k in ["rested", "on_pad", "fault_frames"]:
                        r[k] = int(r[k])
                result.append(summarize(rows, case))
            self.assertEqual(result, json.loads((root / "summary.json").read_text()))


if __name__ == "__main__":
    unittest.main()

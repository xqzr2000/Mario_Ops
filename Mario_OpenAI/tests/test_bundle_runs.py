"""Offline checks for tools/bundle_runs.py (no git push involved)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import bundle_runs  # noqa: E402


def fake_run(root: Path, n: int, **summary) -> None:
    run = root / f"run_{n:04d}"
    (run / "frames").mkdir(parents=True)
    (run / "frames" / "frame_0000_x0040.png").write_bytes(b"png")
    (run / "run.mp4").write_bytes(b"mp4")
    (run / "trace.jsonl").write_text("{}\n")
    base = {"harness_version": 3, "model": "gpt-6.3-astra", "flag_get": False,
            "final_x_position": 1000, "max_x_position": 1000, "game_seconds": 10.0,
            "stop_reason": "died", "api_calls": 10, "estimated_cost_usd": 1.0}
    (run / "summary.json").write_text(json.dumps({**base, **summary}))


class BundleTests(unittest.TestCase):
    def test_parse_runs(self):
        self.assertEqual(bundle_runs.parse_runs("7-9,12"), [7, 8, 9, 12])
        self.assertEqual(bundle_runs.parse_runs("run_0003, run_0001"), [1, 3])
        for bad in ("", "9-7", "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bundle_runs.parse_runs(bad)

    def test_conditions_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            fake_run(runs, 1, harness_version=2)                     # old V2 game
            fake_run(runs, 2, memory_updates=4)                      # V3 before the switch
            fake_run(runs, 3, game_notes=True, flag_get=True, final_x_position=3161)
            fake_run(runs, 4, game_notes=False, final_x_position=1500)
            fake_run(runs, 5, game_notes=False, provider="zai", model="glm-5.3-flash",
                     estimated_cost_usd=0.02)
            dest = Path(tmp) / "out" / "r1"
            manifest = bundle_runs.build_round("r1", [1, 2, 3, 4, 5], runs, [], dest)

            by_run = {r["run"]: r for r in manifest["runs"]}
            self.assertIsNone(by_run["run_0001"]["game_notes"])
            self.assertTrue(by_run["run_0002"]["game_notes"])
            self.assertEqual(by_run["run_0002"]["note_updates"], 4)
            self.assertEqual(by_run["run_0005"]["provider"], "zai")

            conditions = [(c["provider"], c["harness_version"], c["game_notes"], c["runs"], c["flags"])
                          for c in manifest["conditions"]]
            self.assertEqual(conditions, [
                ("openai", 3, True, 2, 1),
                ("openai", 3, False, 1, 0),
                ("openai", 2, None, 1, 0),
                ("zai", 3, False, 1, 0),
            ])
            md = (dest / "results.md").read_text()
            for label in ("V3 + in-game notes", "V3, notes off", "V2 (no notes)"):
                self.assertIn(label, md)
            self.assertEqual(json.loads((dest / "round.json").read_text())["round"], "r1")
            self.assertTrue((dest / "run_0003" / "run.mp4").is_file())
            self.assertTrue((dest / "run_0003" / "frames" / "frame_0000_x0040.png").is_file())

    def test_effort_speed_and_api_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            speed = {"provider": "deepseek", "model": "deepseek-flash", "game_notes": True,
                     "api_seconds": 50.0, "reasoning_tokens": 500}
            fake_run(runs, 1, reasoning_effort="low", flag_get=True, final_x_position=3161, **speed)
            fake_run(runs, 2, reasoning_effort="low", **speed)
            fake_run(runs, 3, reasoning_effort="low", stop_reason="api error", **speed)
            fake_run(runs, 4, reasoning_effort="max", **speed)
            dest = Path(tmp) / "out" / "r2"
            manifest = bundle_runs.build_round("r2", [1, 2, 3, 4], runs, [], dest)

            by_effort = {c["reasoning_effort"]: c for c in manifest["conditions"]}
            self.assertEqual(set(by_effort), {"low", "max"})
            low = by_effort["low"]
            self.assertEqual((low["runs"], low["flags"], low["api_error_games"]), (2, 1, 1))
            self.assertEqual((low["seconds_per_call"], low["reasoning_tokens_per_call"]), (5.0, 50))
            md = (dest / "results.md").read_text()
            self.assertIn("| Effort |", md)
            self.assertIn("1 game(s) ended on an API error", md)

    def test_refuses_big_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            fake_run(runs, 1)
            (runs / "run_0001" / "run.mp4").write_bytes(b"0" * (bundle_runs.MAX_FILE_BYTES + 1))
            with self.assertRaisesRegex(SystemExit, "over 5 MB"):
                bundle_runs.build_round("r1", [1], runs, [], Path(tmp) / "out" / "r1")


if __name__ == "__main__":
    unittest.main()

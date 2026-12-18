"""Offline checks. Run from Mario_OpenAI with python -m unittest discover -s tests."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx
import openai

import benchmark
import config
import openai_play


class BenchmarkTests(unittest.TestCase):
    def test_profile_order_and_baseline(self):
        profiles = benchmark.comparison_profiles("new", "old")
        self.assertEqual(profiles[0][2:], profiles[1][2:])
        self.assertEqual([p.model for p in profiles], ["old"] + ["new"] * 4)
        self.assertEqual(
            [p[2:] for p in profiles[1:]],
            [("low", 3, 0), ("high", 3, 0), ("high", 5, 0), ("high", 5, 3)],
        )
        self.assertEqual(profiles[1:], benchmark.comparison_profiles("new", None))

    def test_peak_and_time_threshold(self):
        rows = [
            {
                "nes_frames": n,
                "game_seconds": n / 60,
                "flag_get": False,
                "api_calls": 1,
                "final_x_position": 100,
                "max_x_position": x,
            }
            for n, x in [(1200, 150), (1201, 160)]
        ]
        profile = benchmark.comparison_profiles("new", None)[0]
        result = benchmark.aggregate_runs(rows, profile, 2, 80)
        self.assertEqual(result["past_20s_rate"], 0.5)
        self.assertEqual(result["best_x"], 160)
        self.assertEqual(result["median_peak_x"], 155)
        self.assertEqual(result["final_x"]["median"], 100)

    def test_missing_baseline_preserves_other_results(self):
        row = {
            "nes_frames": 60,
            "game_seconds": 1,
            "flag_get": False,
            "api_calls": 1,
            "final_x_position": 100,
            "max_x_position": 110,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            args = [
                "benchmark.py",
                "--compare",
                "--runs",
                "1",
                "--baseline-model",
                "old",
                "--model",
                "new",
                "--output",
                str(output),
            ]
            with (
                patch.dict(os.environ, OPENAI_API_KEY="offline", STOP_ON_DEATH="0"),
                patch("sys.argv", args),
                patch.object(
                    benchmark,
                    "run_once",
                    side_effect=[RuntimeError("unavailable"), row, row, row, row],
                ) as run,
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
                self.assertRaisesRegex(SystemExit, "incomplete"),
            ):
                benchmark.main()
            profiles = json.loads(output.read_text())["profiles"]
            self.assertEqual([p["successful_runs"] for p in profiles], [0, 1, 1, 1, 1])
            self.assertTrue(all(c.args[0]["STOP_ON_DEATH"] == "1" for c in run.call_args_list))
            self.assertEqual(run.call_args_list[0].args[0]["OPENAI_MODEL"], "old")
            self.assertEqual(run.call_args_list[-1].args[0]["STATEFUL_TURNS"], "3")

    def test_emulator_with_mock_responses(self):
        requests = []

        def reply(request):
            requests.append(json.loads(request.content))
            decision = {
                "scene": {
                    "airborne": False,
                    "hazard_type": "none",
                    "hazard_distance": "none",
                    "risk": "low",
                },
                "plan": [{"action": 3, "frames": 12}],
                "reobserve_after": 12,
                "confidence": 0.8,
                "note": "offline",
            }
            return httpx.Response(
                200,
                json={
                    "id": f"resp_{len(requests)}",
                    "object": "response",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": json.dumps(decision)}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 1000,
                        "output_tokens": 100,
                        "input_tokens_details": {
                            "cached_tokens": 100,
                            "cache_write_tokens": 200,
                        },
                    },
                },
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, OPENAI_API_KEY="offline"),
            patch.multiple(
                config,
                RUNS_DIR=tmp,
                STATEFUL_TURNS=3,
                MAX_DECISIONS=4,
                TEMPORAL_FRAMES=5,
                TEMPORAL_SAMPLE_EVERY_N_FRAMES=6,
                STUCK_MIN_DX=0,
                LAND_BEFORE_DECIDING=False,
            ),
            httpx.Client(transport=httpx.MockTransport(reply)) as http,
            patch("openai_agent.OpenAI", return_value=openai.OpenAI(http_client=http)),
            redirect_stdout(StringIO()),
        ):
            openai_play.main()
            run = Path(tmp) / "run_0001"
            result = json.loads((run / "summary.json").read_text())
            self.assertGreater((run / "run.mp4").stat().st_size, 0)
            self.assertEqual(result["nes_frames"], 49)
            self.assertEqual(result["game_seconds"], round(49 / 60, 3))
            self.assertGreater(result["max_x_position"], 40)
            self.assertEqual(result["cache_write_tokens"], 800)
            self.assertEqual(
                [r.get("previous_response_id") for r in requests],
                [None, "resp_1", "resp_2", None],
            )
            self.assertEqual(
                [
                    sum(c["type"] == "input_image" for c in r["input"][0]["content"])
                    for r in requests
                ],
                [1, 3, 5, 5],
            )

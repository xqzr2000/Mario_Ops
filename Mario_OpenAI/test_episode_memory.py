"""Offline V3 tests using the NES emulator and simulated Responses API calls."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import config
import openai_play
from episode_memory import EpisodeMemory
from openai_agent import ACTION_NAMES, DECISION_SCHEMA


class EpisodeTests(unittest.TestCase):
    def test_revise_and_clear(self):
        memory = EpisodeMemory()
        with redirect_stdout(StringIO()):
            memory.update({"slot": 2, "text": "first"})
            memory.update(None)
            self.assertIn("2. first", memory.context())
            memory.update({"slot": 2, "text": "revised"})
            self.assertNotIn("2. first", memory.context())
            self.assertIn("2. revised", memory.context())
            memory.update({"slot": 2, "text": ""})
            self.assertEqual(memory.context(), EpisodeMemory().context())
            self.assertEqual(memory.updates, 3)

    def test_measurements_across_segments(self):
        memory = EpisodeMemory()
        memory.record(1, "right+A+B", [(40, 79), (42, 83), (45, 82)])
        memory.record(2, "A", [(45, 82), (47, 81)])
        self.assertIn("dx=+5 dy=+3 dy_range=[+0,+4]", memory.context())
        self.assertIn("A held for 3f", memory.context())
        memory.record(2, "NOOP", [(47, 81), (48, 79)])
        self.assertIn("A released for 1f", memory.context())
        for d in range(3, 16):
            memory.record(d, "right", [(48, 79), (48, 79)])
        self.assertNotIn("d1 ", memory.context())
        self.assertEqual(len(memory.recent), 12)

    def test_independent_games_without_recovery_or_extra_calls(self):
        self.assertEqual(
            ACTION_NAMES, ["NOOP", "right", "right+A", "right+B", "right+A+B", "A", "left"]
        )
        self.assertNotIn("memory_update", DECISION_SCHEMA["properties"])
        requests = []

        def respond(**request):
            requests.append(request)
            decision = {
                "scene": {
                    "airborne": False,
                    "hazard_type": "none",
                    "hazard_distance": "none",
                    "risk": "critical",
                },
                "plan": [{"action": 0, "frames": 20}],
                "reobserve_after": 20,
                "confidence": 0.8,
                "note": "test",
                "memory_update": {"slot": 1, "text": "ephemeral lesson"}
                if len(requests) == 2
                else None,
            }
            return SimpleNamespace(output_text=json.dumps(decision))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, OPENAI_API_KEY="offline"),
            patch.multiple(
                config,
                HARNESS_VERSION=3,
                RUNS_DIR=tmp,
                STATEFUL_TURNS=0,
                MAX_DECISIONS=5,
                MAX_FRAMES=38,
                STUCK_FALLBACK_AFTER=1,
                STUCK_MAX_FRAMES=8,
                RISK_CRITICAL_MAX_FRAMES=8,
                SAVE_TRACE=True,
                LAND_BEFORE_DECIDING=False,
            ),
            patch("openai_agent.OpenAI") as client,
            redirect_stdout(StringIO()) as console,
        ):
            client.return_value.responses.create.side_effect = respond
            openai_play.main()
            openai_play.main()
            self.assertEqual(len(requests), 10)
            self.assertIn("[memory 1] ephemeral lesson", console.getvalue())
            self.assertNotIn("SCRIPTED", console.getvalue())
            for i, request in enumerate(requests):
                self.assertFalse(request["store"])
                self.assertNotIn("previous_response_id", request)
                self.assertIn("memory_update", request["text"]["format"]["schema"]["required"])
                prompt = request["input"][0]["content"][0]["text"]
                self.assertEqual("ephemeral lesson" in prompt, 2 <= i < 5)
                self.assertEqual("d1 NOOP 8f" in prompt, i % 5 != 0)
                self.assertNotIn("NOOP 20f", prompt)

            for i in (1, 2):
                run = Path(tmp) / f"run_{i:04d}"
                data = json.loads((run / "summary.json").read_text())
                self.assertEqual(data["harness_version"], 3)
                self.assertEqual(data["memory_updates"], int(i == 1))
                self.assertEqual(data["decision_log"][-1]["executed_plan"][0]["frames"], 5)
                self.assertNotIn("ephemeral lesson", json.dumps(data))
                self.assertNotIn("ephemeral lesson", (run / "trace.jsonl").read_text())

    def test_invalid_plan_never_moves_mario(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, OPENAI_API_KEY="offline"),
            patch.multiple(config, HARNESS_VERSION=3, RUNS_DIR=tmp, STATEFUL_TURNS=0),
            patch("openai_agent.OpenAI") as client,
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(SystemExit, "Invalid model plan"),
        ):
            client.return_value.responses.create.return_value.output_text = '{"plan":[]}'
            openai_play.main()
        client.return_value.responses.create.assert_called_once()

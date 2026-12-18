"""Offline V3 tests using the NES emulator and simulated API calls.

Run from Mario_OpenAI:  python -m unittest discover -s tests
No API key or network is needed; every model reply is faked.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import BadRequestError

import config
import openai_agent
import openai_play
from game_notes import GameNotes, MovementLog
from openai_agent import (
    ACTION_NAMES,
    DECISION_SCHEMA,
    V3_BASE_PROMPT,
    V3_PROMPT,
    V3_SCHEMA,
    schema_errors,
)

# Fingerprints of the prompt and schema behind the two V3 flag runs
# (V3 at 77d2d07). The with-notes condition must keep sending exactly these.
FLAG_RUN_PROMPT_SHA256 = "5e947351f89a6f685dabb7954ed55fcfd57a30011769aaaddf0f39fbfe6a9b52"
FLAG_RUN_SCHEMA_SHA256 = "c31bc26767ad2b2a69545fc40e89894a0a2cff75d0c198d468498e81a23e3f04"


def decision(memory_update=None, **overrides) -> dict:
    d = {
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
        "memory_update": memory_update,
    }
    d.update(overrides)
    return d


def chat_reply(obj, prompt_tokens=100, cached=40, completion=50, reasoning=30):
    text = obj if isinstance(obj, str) else json.dumps(obj)
    return SimpleNamespace(
        id="chat-1",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
        ),
    )


V3_GAME = dict(
    HARNESS_VERSION=3,
    STATEFUL_TURNS=0,
    MAX_DECISIONS=5,
    MAX_FRAMES=38,
    STUCK_FALLBACK_AFTER=1,
    STUCK_MAX_FRAMES=8,
    RISK_CRITICAL_MAX_FRAMES=8,
    SAVE_TRACE=True,
    LAND_BEFORE_DECIDING=False,
)

CHAT_PROVIDERS = {
    "deepseek": dict(
        PROVIDER="deepseek",
        API_STYLE="chat",
        API_KEY_ENV="DEEPSEEK_API_KEY",
        API_BASE_URL="https://api.deepseek.com",
        MODEL="deepseek-flash",
        REASONING_EFFORT="max",
        MAX_OUTPUT_TOKENS=32000,
        FORMAT_RETRIES=1,
    ),
    "zai": dict(
        PROVIDER="zai",
        API_STYLE="chat",
        API_KEY_ENV="ZAI_API_KEY",
        API_BASE_URL="https://api.z.ai/api/paas/v4/",
        MODEL="glm-5.3-flash",
        REASONING_EFFORT="max",
        MAX_OUTPUT_TOKENS=32000,
        FORMAT_RETRIES=1,
    ),
}


class MovementAndNotesTests(unittest.TestCase):
    def test_revise_and_clear_are_logged(self):
        notes = GameNotes()
        with redirect_stdout(StringIO()):
            self.assertEqual(
                notes.update({"slot": 2, "text": "first"}, decision=1, nes_frame=10)["change"],
                "write",
            )
            self.assertIsNone(notes.update(None, decision=2, nes_frame=20))
            self.assertIn("2. first", notes.context())
            self.assertEqual(
                notes.update({"slot": 2, "text": " revised  text "}, 3, 30)["change"], "revise"
            )
            self.assertIsNone(notes.update({"slot": 2, "text": "revised text"}, 4, 40))
            self.assertNotIn("2. first", notes.context())
            self.assertEqual(notes.update({"slot": 2, "text": ""}, 5, 50)["change"], "clear")
        self.assertEqual(notes.context(), GameNotes().context())
        self.assertEqual(notes.updates, 3)
        self.assertEqual(
            [(e["decision"], e["nes_frame"], e["slot"], e["change"], e["text"]) for e in notes.history],
            [(1, 10, 2, "write", "first"), (3, 30, 2, "revise", "revised text"), (5, 50, 2, "clear", "")],
        )

    def test_invalid_update_changes_nothing(self):
        notes = GameNotes()
        for bad in ({"slot": 7, "text": "x"}, {"slot": True, "text": "x"}, {"slot": "1", "text": "x"},
                    {"slot": 1, "text": 3}, ["slot"]):
            with self.assertRaises(ValueError):
                notes.update(bad)
        self.assertEqual((notes.notes, notes.updates, notes.history), ({}, 0, []))

    def test_measurements_across_segments(self):
        moves = MovementLog()
        moves.record(1, "right+A+B", [(40, 79), (42, 83), (45, 82)])
        moves.record(2, "A", [(45, 82), (47, 81)])
        self.assertIn("dx=+5 dy=+3 dy_range=[+0,+4]", moves.context())
        self.assertIn("A held for 3f", moves.context())
        moves.record(2, "NOOP", [(47, 81), (48, 79)])
        self.assertIn("A released for 1f", moves.context())
        for d in range(3, 16):
            moves.record(d, "right", [(48, 79), (48, 79)])
        self.assertNotIn("d1 ", moves.context())
        self.assertEqual(len(moves.recent), 12)

    def test_flag_run_prompt_and_schema_unchanged(self):
        self.assertEqual(hashlib.sha256(V3_PROMPT.encode()).hexdigest(), FLAG_RUN_PROMPT_SHA256)
        self.assertEqual(
            hashlib.sha256(json.dumps(V3_SCHEMA, sort_keys=True).encode()).hexdigest(),
            FLAG_RUN_SCHEMA_SHA256,
        )
        # Without notes: same opening, nothing about notes, no memory_update.
        self.assertTrue(V3_PROMPT.startswith(V3_BASE_PROMPT))
        for word in ("note", "memory_update", "slot"):
            self.assertNotIn(word, V3_BASE_PROMPT)
        self.assertIn("executed input history", V3_BASE_PROMPT)

    def test_schema_check(self):
        self.assertEqual(schema_errors(decision(), DECISION_SCHEMA), [])
        self.assertEqual(schema_errors(decision({"slot": 3, "text": "x"}), V3_SCHEMA), [])
        bad = decision(scene={"airborne": 1, "hazard_type": "lava", "hazard_distance": "none"})
        errors = schema_errors(bad, DECISION_SCHEMA)
        self.assertTrue(any("airborne" in e for e in errors))
        self.assertTrue(any("lava" in e for e in errors))
        self.assertTrue(any("risk: missing" in e for e in errors))
        self.assertTrue(schema_errors(decision({"slot": 9, "text": "x"}), V3_SCHEMA))
        self.assertTrue(schema_errors(decision(plan=[{"action": True, "frames": 2}]), DECISION_SCHEMA))
        self.assertTrue(schema_errors({**decision(), "memory_update": None} | {"plan": "x"}, V3_SCHEMA))


class OpenAIGameTests(unittest.TestCase):
    def test_independent_games_with_notes_logged(self):
        self.assertEqual(
            ACTION_NAMES, ["NOOP", "right", "right+A", "right+B", "right+A+B", "A", "left"]
        )
        self.assertNotIn("memory_update", DECISION_SCHEMA["properties"])
        requests = []

        def respond(**request):
            requests.append(request)
            update = {"slot": 1, "text": "ephemeral lesson"} if len(requests) == 2 else None
            return SimpleNamespace(output_text=json.dumps(decision(update)))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, OPENAI_API_KEY="offline"),
            patch.multiple(config, RUNS_DIR=tmp, GAME_NOTES=True, **V3_GAME),
            patch("openai_agent.OpenAI") as client,
            redirect_stdout(StringIO()) as console,
        ):
            client.return_value.responses.create.side_effect = respond
            openai_play.main()
            openai_play.main()
            self.assertEqual(len(requests), 10)
            self.assertIn("[note 1] ephemeral lesson", console.getvalue())
            self.assertIn("empty in-game notes", console.getvalue())
            self.assertNotIn("SCRIPTED", console.getvalue())
            for i, request in enumerate(requests):
                self.assertFalse(request["store"])
                self.assertNotIn("previous_response_id", request)
                self.assertEqual(request["instructions"], V3_PROMPT)
                self.assertIn("memory_update", request["text"]["format"]["schema"]["required"])
                prompt = request["input"][0]["content"][0]["text"]
                # Notes last one game: written in decision 2 of game 1 only.
                self.assertEqual("ephemeral lesson" in prompt, 2 <= i < 5)
                self.assertEqual("d1 NOOP 8f" in prompt, i % 5 != 0)
                self.assertIn("Your tentative notes this life:", prompt)
                self.assertNotIn("NOOP 20f", prompt)

            for i in (1, 2):
                run = Path(tmp) / f"run_{i:04d}"
                data = json.loads((run / "summary.json").read_text())
                self.assertEqual(data["harness_version"], 3)
                self.assertTrue(data["game_notes"])
                self.assertEqual((data["provider"], data["api_style"]), ("openai", "responses"))
                self.assertEqual(data["note_updates"], int(i == 1))
                self.assertEqual(data["decision_log"][-1]["executed_plan"][0]["frames"], 5)
                trace = [json.loads(line) for line in (run / "trace.jsonl").read_text().splitlines()]
                if i == 1:
                    # The note is saved for analysis, with when it was written.
                    event = data["note_history"][0]
                    self.assertEqual(
                        (event["decision"], event["slot"], event["change"], event["text"]),
                        (2, 1, "write", "ephemeral lesson"),
                    )
                    self.assertEqual(event["nes_frame"], data["decision_log"][1]["nes_frame"])
                    self.assertEqual(data["decision_log"][1]["note_update"], event)
                    self.assertEqual(trace[1]["note_update"], event)
                    self.assertEqual(data["final_notes"], {"1": "ephemeral lesson"})
                else:
                    self.assertEqual((data["note_history"], data["final_notes"]), ([], {}))
                    self.assertNotIn("ephemeral lesson", json.dumps(data))

    def test_without_notes_only_the_notes_go(self):
        requests = []

        def respond(**request):
            requests.append(request)
            # A stray memory_update must be ignored, not applied.
            return SimpleNamespace(output_text=json.dumps(decision({"slot": 1, "text": "x"})))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, OPENAI_API_KEY="offline"),
            patch.multiple(config, RUNS_DIR=tmp, GAME_NOTES=False, **V3_GAME),
            patch("openai_agent.OpenAI") as client,
            redirect_stdout(StringIO()) as console,
        ):
            client.return_value.responses.create.side_effect = respond
            openai_play.main()
            self.assertIn("in-game notes OFF", console.getvalue())
            self.assertNotIn("[note", console.getvalue())
            self.assertNotIn("SCRIPTED", console.getvalue())
            self.assertEqual(len(requests), 5)
            for i, request in enumerate(requests):
                self.assertEqual(request["instructions"], V3_BASE_PROMPT)
                self.assertEqual(request["text"]["format"]["schema"], DECISION_SCHEMA)
                self.assertFalse(request["store"])
                prompt = request["input"][0]["content"][0]["text"]
                self.assertNotIn("notes", prompt)
                # The measured movement log is still there.
                self.assertIn("Executed inputs this life", prompt)
                self.assertEqual("d1 NOOP 8f" in prompt, i > 0)
            data = json.loads((Path(tmp) / "run_0001" / "summary.json").read_text())
            self.assertFalse(data["game_notes"])
            self.assertEqual((data["note_updates"], data["note_history"], data["final_notes"]), (0, [], {}))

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


class ChatProviderTests(unittest.TestCase):
    def run_game(self, provider, replies, notes=True, max_decisions=3, **overrides):
        calls = []
        replies = list(replies)

        def respond(**request):
            calls.append(request)
            reply = replies.pop(0) if len(replies) > 1 else replies[0]
            if isinstance(reply, Exception):
                raise reply
            return chat_reply(reply)

        settings = CHAT_PROVIDERS[provider]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {settings["API_KEY_ENV"]: "offline-key"}),
            patch.multiple(
                config, RUNS_DIR=tmp, GAME_NOTES=notes,
                **{**V3_GAME, "MAX_DECISIONS": max_decisions, **settings, **overrides},
            ),
            patch("openai_agent.OpenAI") as client,
            redirect_stdout(StringIO()) as console,
        ):
            client.return_value.chat.completions.create.side_effect = respond
            error = None
            try:
                openai_play.main()
            except SystemExit as exc:
                error = exc
            summary = json.loads((Path(tmp) / "run_0001" / "summary.json").read_text())
            client_kwargs = client.call_args.kwargs
            client.return_value.responses.create.assert_not_called()
        return calls, summary, console.getvalue(), client_kwargs, error

    def test_request_shape_per_provider(self):
        for provider in ("deepseek", "zai"):
            with self.subTest(provider=provider):
                update = {"slot": 2, "text": "a running jump clears the pit"}
                calls, summary, console, client_kwargs, error = self.run_game(
                    provider, [decision(update), decision()]
                )
                self.assertIsNone(error)
                settings = CHAT_PROVIDERS[provider]
                self.assertEqual(client_kwargs["base_url"], settings["API_BASE_URL"])
                self.assertEqual(client_kwargs["api_key"], "offline-key")
                request = calls[0]
                self.assertEqual(request["model"], settings["MODEL"])
                self.assertEqual(request["reasoning_effort"], "max")
                self.assertEqual(request["extra_body"], {"thinking": {"type": "enabled"}})
                self.assertEqual(request["response_format"], {"type": "json_object"})
                self.assertEqual(request["max_tokens"], 32000)
                system, user = request["messages"]
                # Same instructions as OpenAI, plus the schema as text.
                self.assertTrue(system["content"].startswith(V3_PROMPT))
                self.assertIn("json object", system["content"])
                self.assertIn(json.dumps(V3_SCHEMA, separators=(",", ":")), system["content"])
                texts = [p["text"] for p in user["content"] if p["type"] == "text"]
                images = [p["image_url"] for p in user["content"] if p["type"] == "image_url"]
                self.assertIn("decision: 1", texts[0])
                self.assertIn("Your tentative notes this life:", texts[0])
                self.assertTrue(images and all(i["url"].startswith("data:image/png;base64,") for i in images))
                self.assertEqual(all("detail" in i for i in images), provider == "deepseek")
                self.assertEqual("temperature" in request, provider == "zai")
                self.assertIn("a running jump clears the pit", user_text(calls[1]))

                self.assertEqual(summary["provider"], provider)
                self.assertEqual(summary["model"], settings["MODEL"])
                self.assertEqual(summary["api_style"], "chat")
                self.assertFalse(summary["structured_outputs"])
                self.assertEqual(summary["note_updates"], 1)
                self.assertEqual(summary["final_notes"], {"2": "a running jump clears the pit"})
                n = summary["api_calls"]
                self.assertEqual(n, len(calls))
                self.assertEqual(
                    (summary["input_tokens"], summary["cached_input_tokens"],
                     summary["output_tokens"], summary["reasoning_tokens"]),
                    (100 * n, 40 * n, 50 * n, 30 * n),
                )
                self.assertGreater(summary["estimated_cost_usd"], 0)

    def test_without_notes_on_a_chat_provider(self):
        calls, summary, console, _, error = self.run_game("zai", [decision()], notes=False)
        self.assertIsNone(error)
        system = calls[0]["messages"][0]["content"]
        self.assertTrue(system.startswith(V3_BASE_PROMPT))
        self.assertNotIn("memory_update", system)
        self.assertNotIn("notes", user_text(calls[0]))
        self.assertFalse(summary["game_notes"])

    def test_one_reask_then_continue(self):
        missing_scene = {k: v for k, v in decision().items() if k != "scene"}
        calls, summary, console, _, error = self.run_game(
            "deepseek", ["   ", decision(), missing_scene, decision()], max_decisions=2
        )
        self.assertIsNone(error)
        self.assertEqual(summary["format_retries"], 2)
        self.assertEqual(summary["api_calls"], 4)
        self.assertEqual(summary["decisions"], 2)
        self.assertEqual(console.count("[format]"), 2)
        self.assertEqual(calls[0], calls[1])  # the re-ask repeats the request

    def test_two_bad_replies_end_the_game(self):
        calls, summary, console, _, error = self.run_game(
            "zai", [decision(), "not json", decision(plan=[])], max_decisions=5
        )
        self.assertIsNotNone(error)
        self.assertIn("Invalid model plan", str(error))
        self.assertEqual(summary["stop_reason"], "invalid model plan")
        self.assertEqual((summary["decisions"], summary["api_calls"]), (1, 3))

    def test_thinking_off_on_deepseek(self):
        calls, summary, console, _, error = self.run_game(
            "deepseek", [decision()], REASONING_EFFORT="none", THINKING=False
        )
        self.assertIsNone(error)
        self.assertEqual(calls[0]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertNotIn("reasoning_effort", calls[0])
        self.assertEqual((summary["reasoning_effort"], summary["thinking"]), ("none", False))

    def test_speed_is_printed_and_saved(self):
        calls, summary, console, _, error = self.run_game(
            "zai", [decision()], REASONING_EFFORT="low"
        )
        self.assertIsNone(error)
        self.assertEqual(calls[0]["reasoning_effort"], "low")
        self.assertEqual(console.count("speed: "), summary["api_calls"])
        self.assertIn("30 reasoning tokens", console)
        self.assertEqual(summary["reasoning_tokens_per_call"], 30)
        self.assertIsNotNone(summary["seconds_per_call"])

    def test_api_failure_saves_the_game(self):
        flaky = ConnectionError("provider unreachable")
        calls, summary, console, _, error = self.run_game(
            "deepseek", [decision(), flaky], max_decisions=5, API_MAX_RETRIES=2
        )
        self.assertIn("API error", str(error))
        self.assertEqual(summary["stop_reason"], "api error")
        self.assertEqual((summary["decisions"], summary["api_calls"], summary["failed_calls"]), (1, 1, 2))
        self.assertEqual(len(calls), 3)  # one good call, then two attempts

    def test_rejected_request_is_not_retried(self):
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.z.ai/x"))
        rejected = BadRequestError("thinking cannot be disabled", response=response, body=None)
        calls, summary, console, _, error = self.run_game("zai", [rejected], API_MAX_RETRIES=4)
        self.assertIn("API error", str(error))
        self.assertEqual(len(calls), 1)
        self.assertEqual(summary["stop_reason"], "api error")
        self.assertEqual(summary["failed_calls"], 1)


def user_text(request) -> str:
    return " ".join(p["text"] for p in request["messages"][1]["content"] if p["type"] == "text")


class ConfigTests(unittest.TestCase):
    def resolve(self, **env) -> dict:
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(("OPENAI_", "MODEL", "REASONING", "GAME_NOTES", "MAX_OUTPUT",
                                      "API_BASE_URL"))}
        out = subprocess.run(
            [sys.executable, "-c",
             "import config, json; print(json.dumps([config.PROVIDER, config.MODEL, "
             "config.REASONING_EFFORT, config.MAX_OUTPUT_TOKENS, config.API_KEY_ENV, "
             "config.GAME_NOTES, config.FORMAT_RETRIES, config.PROMPT_CACHE_KEY, "
             "config.INPUT_USD_PER_MTOK, config.THINKING, config.API_BASE_URL]))"],
            env={**clean, **env}, capture_output=True, text=True,
            cwd=Path(__file__).resolve().parent.parent, check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])

    def test_provider_defaults_and_overrides(self):
        self.assertEqual(
            self.resolve(),
            ["openai", "gpt-6.3-astra", "low", 2000, "OPENAI_API_KEY", True, 0, "mario-openai-v2", 8.0, True, None],
        )
        # The README's Astra commands still work with the old variable names.
        self.assertEqual(
            self.resolve(HARNESS_VERSION="3", OPENAI_REASONING_EFFORT="high",
                         OPENAI_MAX_OUTPUT_TOKENS="8000", GAME_NOTES="0")[2:8],
            ["high", 8000, "OPENAI_API_KEY", False, 0, "mario-openai-v3-nonotes"],
        )
        deepseek = self.resolve(MODEL_PROVIDER="deepseek", OPENAI_MODEL="ignored")
        self.assertEqual(
            deepseek[:7], ["deepseek", "deepseek-flash", "low", 32000, "DEEPSEEK_API_KEY", True, 1]
        )
        self.assertFalse(self.resolve(MODEL_PROVIDER="deepseek", REASONING_EFFORT="none")[9])
        self.assertEqual(self.resolve(MODEL_PROVIDER="zai")[2], "low")
        coding = "https://api.z.ai/api/coding/paas/v4"
        self.assertEqual(self.resolve(MODEL_PROVIDER="zai", API_BASE_URL=coding)[10], coding)
        self.assertEqual(self.resolve(MODEL_PROVIDER="zai")[10], "https://api.z.ai/api/paas/v4/")
        self.assertEqual(deepseek[8], 0.30)  # peak input rate, not Astra's
        zai = self.resolve(MODEL_PROVIDER="ZAI", MODEL="glm-5.3-flash", REASONING_EFFORT="max")
        self.assertEqual(zai[:5], ["zai", "glm-5.3-flash", "max", 32000, "ZAI_API_KEY"])
        self.assertEqual(zai[8], 0.15)

    def test_bad_values_fail_fast(self):
        for env in ({"MODEL_PROVIDER": "openrouter"}, {"GAME_NOTES": "off"},
                    {"MODEL_PROVIDER": "zai", "REASONING_EFFORT": "none"},
                    {"MODEL_PROVIDER": "deepseek", "REASONING_EFFORT": "medium"}):
            with self.subTest(env=env), self.assertRaises(subprocess.CalledProcessError):
                self.resolve(**env)


if __name__ == "__main__":
    unittest.main()

"""Astra policy for Mario_OpenAI v2 and v3.

Key differences from v1:
  * receives a temporal packet of screens rather than one still image;
  * uses Responses API Structured Outputs instead of regex JSON recovery;
  * returns structured perception + controller plan + desired reobserve horizon;
  * the harness caps that horizon when risk is high / Mario is airborne / stuck;
  * records cached-input, cache-write and reasoning-token usage.

V3 can run with or without in-game notes (config.GAME_NOTES), and against
three providers (config.PROVIDER). OpenAI keeps the Responses API with
strict Structured Outputs. DeepSeek and Z.ai go through their
OpenAI-compatible Chat Completions endpoints in JSON mode; every reply,
from any provider, is checked against the same schema here.
"""

from __future__ import annotations

import base64
import json
import os
import time
from collections.abc import Iterable

import cv2
import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from openai import APIStatusError, OpenAI

import config
from game_notes import NOTE_CHARS, SLOTS, UPDATE_SCHEMA, GameNotes, MovementLog

ACTION_NAMES = ["+".join(combo) for combo in SIMPLE_MOVEMENT]
N_ACTIONS = len(SIMPLE_MOVEMENT)
ACTION_MENU = "\n".join(f"  {i} = {name}" for i, name in enumerate(ACTION_NAMES))

RISK_CAPS = {
    "low": config.RISK_LOW_MAX_FRAMES,
    "medium": config.RISK_MEDIUM_MAX_FRAMES,
    "high": config.RISK_HIGH_MAX_FRAMES,
    "critical": config.RISK_CRITICAL_MAX_FRAMES,
}


SYSTEM_PROMPT = f"""You control Super Mario Bros. (NES), World 1-1.
Your objective is to move right and reach the flag without dying.

You receive 1-{config.TEMPORAL_FRAMES} screenshots ordered OLDEST to NEWEST.
Use changes between screenshots to infer motion: Mario's horizontal speed,
whether he is rising/falling, enemy motion, scrolling, and closing distance.
The emulator is paused while you answer.

CONTROLLER -- reply only with these action indexes:
{ACTION_MENU}

B is run/dash. A is jump. The game runs at 60 NES frames/second.
Prefer right+B for safe travel. Use right+A+B for running jumps. Avoid left
unless recovering from a blockage. Jump early rather than trying for a
pixel-perfect last-moment jump.

Return a SHORT controller plan and a reobserve_after value. reobserve_after is
how many NES frames you think can safely execute before another vision call.
Use long horizons only for obviously empty ground. Use short horizons around
enemies, pipes, pits, during a jump/fall, or whenever uncertain.

The executor may interrupt your plan even earlier when your reported risk is
high. Therefore put the most urgent action FIRST. If a jump must start now,
start with the jump; do not put a long run-up in front of it.

Your scene assessment must describe the nearest meaningful hazard visible in
the NEWEST frame. risk means risk during the next controller horizon, not the
overall difficulty of the level.
"""


DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "scene": {
            "type": "object",
            "properties": {
                "airborne": {"type": "boolean"},
                "hazard_type": {
                    "type": "string",
                    "enum": [
                        "none",
                        "enemy",
                        "pipe",
                        "pit",
                        "block",
                        "stairs",
                        "unknown",
                    ],
                },
                "hazard_distance": {
                    "type": "string",
                    "enum": ["none", "far", "medium", "near", "immediate"],
                },
                "risk": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                },
            },
            "required": ["airborne", "hazard_type", "hazard_distance", "risk"],
            "additionalProperties": False,
        },
        "confidence": {"type": "number"},
        "note": {"type": "string"},
        "plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "integer"},
                    "frames": {"type": "integer"},
                },
                "required": ["action", "frames"],
                "additionalProperties": False,
            },
        },
        "reobserve_after": {"type": "integer"},
    },
    "required": ["scene", "confidence", "note", "plan", "reobserve_after"],
    "additionalProperties": False,
}


# V3 prompt in two parts. With notes, the parts join into exactly the prompt
# used for the two V3 flag runs (a test checks its SHA-256). Without notes,
# only the base part is sent: the movement log and the invitation to learn
# from evidence stay, everything about notes goes.
V3_BASE_PROMPT = f"""You control Mario in World 1-1. Reach the flag without dying.
The game runs at 60 frames per second and pauses while you answer.
Images are ordered oldest to newest. Assess the scene in the newest one.
Choose only from these controller inputs:
{ACTION_MENU}
A is jump and B is run. Choose the timing and duration of your inputs.
Return a short plan with up to {config.MAX_SEGMENTS_PER_PLAN} segments, each
1 to {config.MAX_FRAMES_PER_SEGMENT} frames. Set reobserve_after to the number
of frames until you want fresh images. Risk can shorten execution. Use the
executed input history to judge what happened, including interrupted plans.

Learn how different inputs affect motion and landing from evidence this life.
You decide when to experiment, how to recover, and which lessons to apply.
"""

V3_NOTES_PROMPT = f"""Treat your notes as hypotheses. Revise them when observations disagree.
Return memory_update=null unless you learned something useful from completed
actions. To write or revise one note, give a slot from 1 to {SLOTS} and text
up to {NOTE_CHARS} characters. Empty text clears that slot. Notes last this
life only. Keep the separate note field about the current decision.
"""

V3_PROMPT = V3_BASE_PROMPT + V3_NOTES_PROMPT

V3_SCHEMA = {
    **DECISION_SCHEMA,
    "properties": {**DECISION_SCHEMA["properties"], "memory_update": UPDATE_SCHEMA},
    "required": [*DECISION_SCHEMA["required"], "memory_update"],
}


def schema_errors(value, schema: dict, path: str = "$") -> list[str]:
    """Check value against the small JSON-schema subset used here.

    OpenAI enforces the schema server-side. DeepSeek and Z.ai only promise a
    JSON object, so their replies are held to the same schema here. Extra
    keys are tolerated (they are never read); everything the harness reads
    must have the right type and, where listed, an allowed value.
    """
    if "anyOf" in schema:
        options = [schema_errors(value, option, path) for option in schema["anyOf"]]
        return [] if any(not errs for errs in options) else min(options, key=len)

    kind = schema.get("type")
    ok = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "null": value is None,
    }.get(kind, True)
    if not ok:
        return [f"{path}: expected {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path}: {value!r} not in {schema['enum']}"]

    errors: list[str] = []
    if kind == "object":
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: missing")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors.extend(schema_errors(value[key], sub, f"{path}.{key}"))
    elif kind == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(schema_errors(item, schema["items"], f"{path}[{i}]"))
    return errors


def json_instructions(schema: dict) -> str:
    """Appended to the system prompt for providers without strict schemas.

    JSON mode on DeepSeek and Z.ai needs the word "json" in the prompt and
    the expected shape spelled out.
    """
    return (
        "\nOUTPUT FORMAT: reply with one json object only, no prose, that "
        "matches this JSON Schema exactly:\n"
        + json.dumps(schema, separators=(",", ":"))
        + "\n"
    )


class ProviderError(RuntimeError):
    """The provider refused the request or kept failing. Ends the game, which is saved."""


class PlanError(RuntimeError):
    """The model returned an unusable decision despite the output schema."""


def describe_plan(plan: Iterable[tuple[int, int]]) -> str:
    return " -> ".join(f"{ACTION_NAMES[a]} x{f}" for a, f in plan)


def truncate_plan(plan: list[tuple[int, int]], max_frames: int) -> list[tuple[int, int]]:
    """Return only the executable prefix of plan within max_frames."""
    max_frames = max(1, int(max_frames))
    used = 0
    out: list[tuple[int, int]] = []
    for action, frames in plan:
        remaining = max_frames - used
        if remaining <= 0:
            break
        take = min(frames, remaining)
        if take > 0:
            out.append((action, take))
            used += take
        if used >= max_frames:
            break
    return out


class OpenAIMarioAgent:
    def __init__(self) -> None:
        self.provider = config.PROVIDER
        self.api_style = config.API_STYLE
        if self.api_style == "responses":
            # Unchanged from the Astra runs: the SDK reads OPENAI_API_KEY.
            self.client = OpenAI(timeout=config.API_TIMEOUT_S, max_retries=0)
        else:
            self.client = OpenAI(
                api_key=os.environ.get(config.API_KEY_ENV),
                base_url=config.API_BASE_URL,
                timeout=config.API_TIMEOUT_S,
                max_retries=0,
            )
        self.model = config.MODEL

        # V3: the measured movement log is always on; the notes are the
        # ablated part. V2 has neither.
        self.v3 = config.HARNESS_VERSION == 3
        self.moves = MovementLog() if self.v3 else None
        self.notes = GameNotes() if self.v3 and config.GAME_NOTES else None
        if not self.v3:
            self.instructions, self.schema = SYSTEM_PROMPT, DECISION_SCHEMA
        elif self.notes:
            self.instructions, self.schema = V3_PROMPT, V3_SCHEMA
        else:
            self.instructions, self.schema = V3_BASE_PROMPT, DECISION_SCHEMA

        self.format_retries = 0
        self.api_calls = 0
        self.failed_calls = 0
        self.input_tokens = 0
        self.cached_input_tokens = 0
        self.cache_write_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.api_seconds = 0.0

        self._previous_response_id: str | None = None
        self._chain_turns = 0

    # ------------------------------------------------------------- encoding
    @staticmethod
    def encode_screen(screen_rgb: np.ndarray) -> str:
        if config.SCREEN_UPSCALE > 1:
            screen_rgb = cv2.resize(
                screen_rgb,
                None,
                fx=config.SCREEN_UPSCALE,
                fy=config.SCREEN_UPSCALE,
                interpolation=cv2.INTER_NEAREST,
            )
        ok, buf = cv2.imencode(".png", cv2.cvtColor(screen_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("PNG encode failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    # ------------------------------------------------------------ telemetry
    @staticmethod
    def build_telemetry(state: dict, observations: list[tuple[int, np.ndarray]]) -> str:
        dx = int(state["x_pos"]) - int(state["prev_x"])
        frames = int(state.get("prev_frames") or 0)
        speed = dx / frames if frames > 0 else None

        newest_frame = observations[-1][0] if observations else int(state.get("frame", 0))
        ages = [newest_frame - frame_no for frame_no, _ in observations]

        lines = [
            f"decision: {state['decision']}",
            f"nes_frame: {state.get('frame', 0)}",
            f"x_pos: {state['x_pos']}",
            f"y_pos: {state['y_pos']}",
            f"level_timer: {state['time']}",
            f"stuck_decisions: {state['stuck']}",
            f"decision_budget_left: {state['budget_left']}",
            f"temporal_frame_ages: {ages} NES frames (oldest -> newest)",
        ]
        if speed is None:
            lines.append("measured_horizontal_speed: unknown (first decision)")
        else:
            lines.append(
                f"measured_horizontal_speed: {speed:.2f} px/NES-frame "
                f"({dx:+d}px over {frames} frames)"
            )
        if state.get("prev_plan"):
            lines.append(f"previous_executed_plan: {state['prev_plan']}")
        if state.get("stuck", 0):
            lines.append(
                "progress_warning: recent controller input made little forward progress"
            )
        return "\n".join(lines)

    def _build_input(
        self,
        telemetry: str,
        observations: list[tuple[int, np.ndarray]],
    ) -> list[dict]:
        if not observations:
            raise ValueError("at least one observation frame is required")

        newest = observations[-1][0]
        content: list[dict] = [
            {
                "type": "input_text",
                "text": (
                    telemetry
                    + "\n\nInspect the chronological screenshots below. "
                    "The last image is the current game state."
                ),
            }
        ]
        for frame_no, screen in observations:
            age = newest - frame_no
            content.append(
                {
                    "type": "input_text",
                    "text": f"Screenshot age: {age} NES frames; frame={frame_no}",
                }
            )
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{self.encode_screen(screen)}",
                    "detail": config.IMAGE_DETAIL,
                }
            )
        return [{"role": "user", "content": content}]

    # --------------------------------------------------------------- usage
    def _record_usage(self, response) -> int:
        """Add this response's usage to the totals; return its reasoning tokens."""
        before = self.reasoning_tokens
        usage = getattr(response, "usage", None)
        if not usage:
            return 0
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)

        in_details = getattr(usage, "input_tokens_details", None)
        if in_details:
            self.cached_input_tokens += int(getattr(in_details, "cached_tokens", 0) or 0)
            self.cache_write_tokens += int(
                getattr(in_details, "cache_write_tokens", 0) or 0
            )

        out_details = getattr(usage, "output_tokens_details", None)
        if out_details:
            self.reasoning_tokens += int(
                getattr(out_details, "reasoning_tokens", 0) or 0
            )

        # Chat Completions names (DeepSeek, Z.ai). Responses objects have
        # none of these, so nothing above is counted twice.
        self.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        cached = int(getattr(prompt_details, "cached_tokens", 0) or 0) if prompt_details else 0
        # DeepSeek also reports its cache hits under its own name.
        cached = cached or int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
        self.cached_input_tokens += cached
        completion_details = getattr(usage, "completion_tokens_details", None)
        if completion_details:
            self.reasoning_tokens += int(
                getattr(completion_details, "reasoning_tokens", 0) or 0
            )
        return self.reasoning_tokens - before

    @property
    def estimated_cost_usd(self) -> float:
        # input_tokens is total input; separate cached/write buckets so they are
        # not also charged at the ordinary input rate.
        ordinary = max(
            0,
            self.input_tokens - self.cached_input_tokens - self.cache_write_tokens,
        )
        total = (
            ordinary * config.INPUT_USD_PER_MTOK
            + self.cached_input_tokens * config.CACHED_INPUT_USD_PER_MTOK
            + self.cache_write_tokens * config.CACHE_WRITE_USD_PER_MTOK
            + self.output_tokens * config.OUTPUT_USD_PER_MTOK
        ) / 1_000_000.0
        return total

    # --------------------------------------------------------------- API
    def _responses_request(self, input_items: list[dict]) -> dict:
        """OpenAI Responses API request. Identical to the V3 flag runs."""
        kwargs = {
            "model": self.model,
            "instructions": self.instructions,
            "input": input_items,
            "max_output_tokens": config.MAX_OUTPUT_TOKENS,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "mario_decision",
                    "strict": True,
                    "schema": self.schema,
                }
            },
            "prompt_cache_key": config.PROMPT_CACHE_KEY,
            "prompt_cache_options": {"ttl": config.PROMPT_CACHE_TTL},
            "store": config.STATEFUL_TURNS > 0,
        }
        if config.REASONING_EFFORT:
            kwargs["reasoning"] = {"effort": config.REASONING_EFFORT}
        if config.STATEFUL_TURNS > 0 and self._previous_response_id:
            kwargs["previous_response_id"] = self._previous_response_id
        return kwargs

    def _chat_request(self, input_items: list[dict]) -> dict:
        """Chat Completions request for DeepSeek and Z.ai.

        Same instructions, telemetry text and screenshots as the OpenAI
        request. The only additions are the JSON-mode format instructions
        (the schema as text) and each provider's thinking switch.
        """
        content = []
        for part in input_items[0]["content"]:
            if part["type"] == "input_text":
                content.append({"type": "text", "text": part["text"]})
            else:
                image = {"url": part["image_url"]}
                if self.provider == "deepseek":
                    image["detail"] = part.get("detail", config.IMAGE_DETAIL)
                content.append({"type": "image_url", "image_url": image})
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.instructions + json_instructions(self.schema)},
                {"role": "user", "content": content},
            ],
            "max_tokens": config.MAX_OUTPUT_TOKENS,
            "response_format": {"type": "json_object"},
            # Say explicitly whether to think; this outranks reasoning_effort.
            "extra_body": {"thinking": {"type": "enabled" if config.THINKING else "disabled"}},
        }
        if config.REASONING_EFFORT and config.THINKING:
            kwargs["reasoning_effort"] = config.REASONING_EFFORT
        if self.provider == "zai":
            # Z.ai's recommended sampling settings for GLM-5.3-Flash.
            kwargs["temperature"] = 1.0
            kwargs["top_p"] = 0.95
        return kwargs

    @staticmethod
    def response_text(response) -> str:
        """The model's JSON text, whichever API produced the response."""
        text = getattr(response, "output_text", None)
        if isinstance(text, str):
            return text
        choices = getattr(response, "choices", None) or []
        if choices:
            return getattr(choices[0].message, "content", None) or ""
        return ""

    def _call(self, input_items: list[dict]):
        last_err = None
        for attempt in range(config.API_MAX_RETRIES):
            t0 = time.time()
            try:
                if self.api_style == "responses":
                    response = self.client.responses.create(
                        **self._responses_request(input_items)
                    )
                else:
                    response = self.client.chat.completions.create(
                        **self._chat_request(input_items)
                    )
                self.api_calls += 1
                seconds = time.time() - t0
                self.api_seconds += seconds
                reasoning = self._record_usage(response)
                # The live speed check: compare with Astra's ~5 s per call.
                print(f"  speed: {seconds:.1f} s, {reasoning} reasoning tokens", flush=True)

                if config.STATEFUL_TURNS > 0:
                    self._previous_response_id = response.id
                    self._chain_turns += 1
                    if self._chain_turns >= config.STATEFUL_TURNS:
                        self._previous_response_id = None
                        self._chain_turns = 0
                return response
            except Exception as exc:  # SDK exposes several transient subclasses
                self.failed_calls += 1
                self.api_seconds += time.time() - t0
                if (
                    isinstance(exc, APIStatusError)
                    and 400 <= exc.status_code < 500
                    and exc.status_code not in (408, 409, 429)
                ):
                    raise ProviderError(
                        f"{self.provider} rejected the request ({exc.status_code}): {exc}"
                    ) from exc
                last_err = exc
                if attempt + 1 == config.API_MAX_RETRIES:
                    break
                backoff = 2**attempt
                print(
                    f"  [api] attempt {attempt + 1}/{config.API_MAX_RETRIES} "
                    f"failed ({type(exc).__name__}: {exc}); retrying in {backoff}s",
                    flush=True,
                )
                time.sleep(backoff)

        raise ProviderError(
            f"{self.provider} call failed after {config.API_MAX_RETRIES} attempts: {last_err}"
        )

    # ----------------------------------------------------------- validation
    @staticmethod
    def _parse_structured(text: str) -> dict:
        if not text:
            raise PlanError("empty structured-output response")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PlanError(f"invalid structured JSON: {exc}") from exc

        if not isinstance(obj, dict):
            raise PlanError("expected a decision object")
        raw_plan = obj.get("plan")
        if not isinstance(raw_plan, list) or not raw_plan:
            raise PlanError("missing plan")

        plan: list[tuple[int, int]] = []
        total = 0
        for seg in raw_plan[: config.MAX_SEGMENTS_PER_PLAN]:
            action = int(seg["action"])
            frames = int(seg["frames"])
            if not 0 <= action < N_ACTIONS:
                raise PlanError(f"invalid action {action}")
            frames = max(1, min(frames, config.MAX_FRAMES_PER_SEGMENT))
            if total + frames > config.MAX_FRAMES_PER_PLAN:
                frames = config.MAX_FRAMES_PER_PLAN - total
            if frames <= 0:
                break
            plan.append((action, frames))
            total += frames
        if not plan:
            raise PlanError("plan became empty after safety clamps")

        obj["_validated_plan"] = plan
        return obj

    @staticmethod
    def _effective_horizon(obj: dict, state: dict) -> int:
        scene = obj["scene"]
        requested = int(obj["reobserve_after"])
        horizon = min(
            max(requested, config.MIN_REOBSERVE_FRAMES),
            config.MAX_REOBSERVE_FRAMES,
            RISK_CAPS[scene["risk"]],
        )

        if scene["airborne"]:
            horizon = min(horizon, config.AIRBORNE_MAX_FRAMES)
        if int(state.get("stuck", 0)) > 0:
            horizon = min(horizon, config.STUCK_MAX_FRAMES)
        if scene["hazard_distance"] == "near":
            horizon = min(horizon, config.NEAR_HAZARD_MAX_FRAMES)
        elif scene["hazard_distance"] == "immediate":
            horizon = min(horizon, config.IMMEDIATE_HAZARD_MAX_FRAMES)

        return max(1, horizon)

    # --------------------------------------------------------------- public
    def _interpret(self, raw: str, state: dict) -> dict:
        """Validate one reply. Raises before anything changes if it is unusable."""
        obj = self._parse_structured(raw)
        errors = schema_errors(obj, self.schema)
        if errors:
            raise PlanError("schema mismatch: " + "; ".join(errors[:3]))
        if self.notes:
            GameNotes.check(obj.get("memory_update"))
        proposed_plan = obj["_validated_plan"]
        horizon = self._effective_horizon(obj, state)
        executable_plan = truncate_plan(proposed_plan, horizon)
        if not executable_plan:
            raise PlanError("adaptive horizon removed the whole plan")
        obj["_horizon"] = horizon
        obj["_executable_plan"] = executable_plan
        return obj

    def decide(
        self,
        observations: list[tuple[int, np.ndarray]],
        state: dict,
    ) -> dict:
        telemetry = self.build_telemetry(state, observations)
        prompt = telemetry
        if self.moves:
            prompt += "\n" + self.moves.context()
        if self.notes:
            prompt += "\n" + self.notes.context()
        input_items = self._build_input(prompt, observations)

        # OpenAI's strict schema makes a malformed reply very rare, and V3
        # never pays for a repair call there. Providers in plain JSON mode
        # get FORMAT_RETRIES re-asks with the identical request.
        for attempt in range(config.FORMAT_RETRIES + 1):
            response = self._call(input_items)
            raw = self.response_text(response)
            try:
                obj = self._interpret(raw, state)
                break
            except (PlanError, KeyError, TypeError, ValueError) as exc:
                if attempt < config.FORMAT_RETRIES:
                    self.format_retries += 1
                    print(f"  [format] {exc} -- asking again", flush=True)
                    continue
                if self.v3:
                    raise PlanError(f"v3 stopped without a scripted action: {exc}") from exc
                # Do not pay for a second repair call. Reobserve quickly instead.
                print(f"  [plan] {exc} -- fallback right+B x8", flush=True)
                return {
                    "plan": [(3, 8)],
                    "proposed_plan": [(3, 8)],
                    "note": f"STRUCTURED OUTPUT FAILURE: {exc}",
                    "scene": {
                        "airborne": False,
                        "hazard_type": "unknown",
                        "hazard_distance": "near",
                        "risk": "critical",
                    },
                    "confidence": 0.0,
                    "requested_reobserve_after": 8,
                    "effective_reobserve_after": 8,
                    "note_update": None,
                    "raw": raw,
                    "telemetry": telemetry,
                    "response_id": getattr(response, "id", None),
                }

        note_update = None
        if self.notes:
            note_update = self.notes.update(
                obj.get("memory_update"),
                decision=state.get("decision"),
                nes_frame=state.get("frame"),
            )
        return {
            "plan": obj["_executable_plan"],
            "proposed_plan": obj["_validated_plan"],
            "note": str(obj.get("note", ""))[:160],
            "scene": obj["scene"],
            "confidence": max(0.0, min(1.0, float(obj.get("confidence", 0.0)))),
            "requested_reobserve_after": int(obj["reobserve_after"]),
            "effective_reobserve_after": obj["_horizon"],
            "note_update": note_update,
            "raw": raw,
            "telemetry": telemetry,
            "response_id": getattr(response, "id", None),
        }

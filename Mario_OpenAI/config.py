"""Configuration for the Mario_OpenAI v2 and v3 vision-control harnesses.

The v2 harness keeps the raw NES environment and 7-action SIMPLE_MOVEMENT
space, but gives the vision model a short temporal window and interrupts long
open-loop plans when the reported scene risk is high.

Every option can be overridden with an environment variable so benchmark runs
can be compared without editing source.
"""

import os

HARNESS_VERSION = int(os.environ.get("HARNESS_VERSION", "2"))
if HARNESS_VERSION not in (2, 3):
    raise ValueError("HARNESS_VERSION must be 2 or 3")

# -------------------------------------------------------------------- game
ENV_NAME = os.environ.get("MARIO_ENV_NAME", "SuperMarioBros-1-1-v0")


# --------------------------------------------------------------- in-game notes
# V3 only. 1 = the model keeps up to six notes during one game (the setup
# behind the two V3 flag runs). 0 = the same harness with the notes, their
# instructions and the memory_update field removed; the measured movement
# log stays. V2 never has notes.
if os.environ.get("GAME_NOTES", "1") not in ("0", "1"):
    raise ValueError("GAME_NOTES must be 0 or 1")
GAME_NOTES = os.environ.get("GAME_NOTES", "1") == "1"

# ---------------------------------------------------------------- provider
# All three are reached with the OpenAI Python SDK. OpenAI uses the
# Responses API with strict Structured Outputs. DeepSeek and Z.ai use their
# OpenAI-compatible Chat Completions endpoints with JSON mode; their output
# is checked against the same schema here and gets one re-ask if it fails.
#
# Thinking effort. Astra at "high" thinks for only ~30-130 reasoning tokens
# and ~5 s per decision. At "max", DeepSeek took ~70 s per decision and once
# spent its whole output budget thinking, so DeepSeek and Z.ai now default to
# "low", their lightest thinking. DeepSeek also accepts "none" (thinking off);
# GLM-5.3-Flash cannot turn thinking off. Every call prints its time and
# reasoning tokens, so the setting can be matched to Astra's speed by
# measurement. REASONING_EFFORT=max restores the earlier setting.
PROVIDERS = {
    "openai": {
        "key_env": "OPENAI_API_KEY",
        "base_url": None,
        "api": "responses",
        "model": "gpt-6.3-astra",
        "effort": "low",
        "max_output_tokens": "2000",
        "timeout_s": "60",
    },
    "deepseek": {
        "key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "api": "chat",
        "model": "deepseek-flash",
        "effort": "low",
        "efforts": ("none", "low", "high", "max"),
        "max_output_tokens": "32000",
        "timeout_s": "300",
    },
    "zai": {
        "key_env": "ZAI_API_KEY",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api": "chat",
        "model": "glm-5.3-flash",
        "effort": "low",
        "efforts": ("low", "high", "max"),
        "max_output_tokens": "32000",
        "timeout_s": "300",
    },
}
PROVIDER = os.environ.get("MODEL_PROVIDER", "openai").strip().lower()
if PROVIDER not in PROVIDERS:
    raise ValueError(f"MODEL_PROVIDER must be one of {sorted(PROVIDERS)}")
_P = PROVIDERS[PROVIDER]
API_KEY_ENV = _P["key_env"]
# Z.ai serves the same models from three endpoints, and a key only works on
# the one it was issued for: https://api.z.ai/api/paas/v4/ (z.ai pay-as-you-go,
# the default), https://api.z.ai/api/coding/paas/v4 (GLM Coding Plan) and
# https://open.bigmodel.cn/api/paas/v4/ (bigmodel.cn). A 401 usually means
# the key and endpoint don't match. API_BASE_URL overrides it.
API_BASE_URL = os.environ.get("API_BASE_URL") or _P["base_url"]
API_STYLE = _P["api"]

# MODEL / REASONING_EFFORT / MAX_OUTPUT_TOKENS / API_TIMEOUT_S work for every
# provider. The older OPENAI_* names still work, for OpenAI only, so earlier
# commands in the README reproduce unchanged.
_legacy = PROVIDER == "openai"
MODEL = (
    os.environ.get("MODEL")
    or (os.environ.get("OPENAI_MODEL") if _legacy else None)
    or _P["model"]
)
REASONING_EFFORT = os.environ.get(
    "REASONING_EFFORT",
    os.environ.get("OPENAI_REASONING_EFFORT", _P["effort"]) if _legacy else _P["effort"],
)
_allowed = _P.get("efforts")
if _allowed and REASONING_EFFORT not in _allowed:
    raise ValueError(
        f"REASONING_EFFORT for {PROVIDER} must be one of {', '.join(_allowed)}"
        + (" (GLM-5.3-Flash cannot turn thinking off)" if PROVIDER == "zai" else "")
    )
# DeepSeek's "none" means non-thinking mode, sent as thinking: disabled.
THINKING = REASONING_EFFORT != "none"
MAX_OUTPUT_TOKENS = int(
    os.environ.get(
        "MAX_OUTPUT_TOKENS",
        os.environ.get("OPENAI_MAX_OUTPUT_TOKENS", _P["max_output_tokens"])
        if _legacy
        else _P["max_output_tokens"],
    )
)
API_MAX_RETRIES = int(os.environ.get("API_MAX_RETRIES", os.environ.get("OPENAI_MAX_RETRIES", "4")))
API_TIMEOUT_S = float(
    os.environ.get(
        "API_TIMEOUT_S",
        os.environ.get("OPENAI_TIMEOUT_S", _P["timeout_s"]) if _legacy else _P["timeout_s"],
    )
)
# Without strict server-side schemas, a malformed reply gets one re-ask.
FORMAT_RETRIES = int(os.environ.get("FORMAT_RETRIES", "0" if API_STYLE == "responses" else "1"))

# Legacy names, kept for tools that still read them.
OPENAI_MODEL = MODEL
OPENAI_REASONING_EFFORT = REASONING_EFFORT
OPENAI_MAX_OUTPUT_TOKENS = MAX_OUTPUT_TOKENS
OPENAI_MAX_RETRIES = API_MAX_RETRIES
OPENAI_TIMEOUT_S = API_TIMEOUT_S

# A stable cache key helps reuse the large, identical instruction/schema prefix.
# OpenAI only; DeepSeek and Z.ai cache automatically.
PROMPT_CACHE_KEY = os.environ.get(
    "PROMPT_CACHE_KEY",
    f"mario-openai-v{HARNESS_VERSION}" + ("" if GAME_NOTES else "-nonotes"),
)
PROMPT_CACHE_TTL = os.environ.get("PROMPT_CACHE_TTL", "30m")

# Optional server-side continuation. 0 = stateless (recommended baseline).
# A non-zero value chains at most N responses, then deliberately resets context
# so old screenshots do not accumulate for the whole level.
STATEFUL_TURNS = int(os.environ.get("STATEFUL_TURNS", "0"))


# ------------------------------------------------------------ image / vision
SCREEN_UPSCALE = int(os.environ.get("SCREEN_UPSCALE", "3"))
IMAGE_DETAIL = os.environ.get("IMAGE_DETAIL", "high")

# Keep the newest N sampled screens. At 6 frames/sample and N=3, Astra normally
# sees roughly t-12, t-6 and t, which exposes direction and velocity visually.
TEMPORAL_FRAMES = int(os.environ.get("TEMPORAL_FRAMES", "3"))
TEMPORAL_SAMPLE_EVERY_N_FRAMES = int(
    os.environ.get("TEMPORAL_SAMPLE_EVERY_N_FRAMES", "6")
)


# ---------------------------------------------------------- decisions / spend
# Temporal control makes more, shorter decisions than v1, so the default call
# ceiling is slightly higher while the NES-frame ceiling stays unchanged.
MAX_DECISIONS = int(os.environ.get("MAX_DECISIONS", "80"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "9000"))

MAX_SEGMENTS_PER_PLAN = int(os.environ.get("MAX_SEGMENTS_PER_PLAN", "4"))
MAX_FRAMES_PER_SEGMENT = int(os.environ.get("MAX_FRAMES_PER_SEGMENT", "60"))
MAX_FRAMES_PER_PLAN = int(os.environ.get("MAX_FRAMES_PER_PLAN", "90"))

# The model requests when it wants another observation. The harness then applies
# a stricter cap based on the model's own structured perception.
MIN_REOBSERVE_FRAMES = int(os.environ.get("MIN_REOBSERVE_FRAMES", "6"))
MAX_REOBSERVE_FRAMES = int(os.environ.get("MAX_REOBSERVE_FRAMES", "60"))
RISK_LOW_MAX_FRAMES = int(os.environ.get("RISK_LOW_MAX_FRAMES", "60"))
RISK_MEDIUM_MAX_FRAMES = int(os.environ.get("RISK_MEDIUM_MAX_FRAMES", "30"))
RISK_HIGH_MAX_FRAMES = int(os.environ.get("RISK_HIGH_MAX_FRAMES", "15"))
RISK_CRITICAL_MAX_FRAMES = int(os.environ.get("RISK_CRITICAL_MAX_FRAMES", "8"))
AIRBORNE_MAX_FRAMES = int(os.environ.get("AIRBORNE_MAX_FRAMES", "10"))
STUCK_MAX_FRAMES = int(os.environ.get("STUCK_MAX_FRAMES", "8"))
NEAR_HAZARD_MAX_FRAMES = int(os.environ.get("NEAR_HAZARD_MAX_FRAMES", "12"))
IMMEDIATE_HAZARD_MAX_FRAMES = int(
    os.environ.get("IMMEDIATE_HAZARD_MAX_FRAMES", "8")
)


# --------------------------------------------------------------- behaviour
STOP_ON_DEATH = os.environ.get("STOP_ON_DEATH", "1") == "1"
STUCK_MIN_DX = int(os.environ.get("STUCK_MIN_DX", "8"))
STUCK_FALLBACK_AFTER = int(os.environ.get("STUCK_FALLBACK_AFTER", "3"))

# Optional old v1 landing experiment. Kept for A/B compatibility, still off by
# default because previous measurements showed that it could add drift.
LAND_BEFORE_DECIDING = os.environ.get("LAND_BEFORE_DECIDING", "0") == "1"
LAND_MAX_FRAMES = int(os.environ.get("LAND_MAX_FRAMES", "90"))
LAND_STABLE_FRAMES = int(os.environ.get("LAND_STABLE_FRAMES", "6"))
LAND_HOLD_ACTION = int(os.environ.get("LAND_HOLD_ACTION", "0"))  # NOOP by default
LAND_DEBUG_Y = os.environ.get("LAND_DEBUG_Y", "0") == "1"


# V3 always runs one independent life with only model-selected inputs.
if HARNESS_VERSION == 3:
    STATEFUL_TURNS = 0
    STOP_ON_DEATH = True
    LAND_BEFORE_DECIDING = False

# ------------------------------------------------------------------- output
RUNS_DIR = os.environ.get("RUNS_DIR", "runs")
CAPTURE_EVERY_N_FRAMES = int(os.environ.get("CAPTURE_EVERY_N_FRAMES", "4"))
VIDEO_FPS = int(os.environ.get("VIDEO_FPS", "15"))
SAVE_EVERY_N_FRAMES = int(os.environ.get("SAVE_EVERY_N_FRAMES", "30"))
SAVE_TRACE = os.environ.get("SAVE_TRACE", "1") == "1"


# --------------------------------------------------------------- cost model
# USD per million tokens: (input, cached input, cache write, output).
# Astra: standard short-context rates, including 30m cache writes.
# https://developers.openai.com/api/docs/models/gpt-6.3-astra
# Keep the previous Astra rates for historical comparisons.
# deepseek-flash: PEAK rates (off-peak is half), so estimates never undershoot.
# https://api-docs.deepseek.com/quick_start/pricing
# glm-5.3-flash: Z.ai list rates (Dec 2026). Check before trusting a total.
_RATES = {
    "gpt-6.3-astra": (8.0, 0.40, 10.0, 40.0),
    "gpt-6-astra": (10.0, 1.0, 12.5, 50.0),
    "deepseek-flash": (0.30, 0.006, 0.0, 1.20),
    "glm-5.3-flash": (0.15, 0.03, 0.0, 0.50),
}
_input, _cached, _write, _output = next(
    (rates for name, rates in _RATES.items()
     if MODEL == name or MODEL.startswith(name + "-")),
    (0.0, 0.0, 0.0, 0.0),
)
INPUT_USD_PER_MTOK = float(os.environ.get("INPUT_USD_PER_MTOK", _input))
CACHED_INPUT_USD_PER_MTOK = float(os.environ.get("CACHED_INPUT_USD_PER_MTOK", _cached))
CACHE_WRITE_USD_PER_MTOK = float(os.environ.get("CACHE_WRITE_USD_PER_MTOK", _write))
OUTPUT_USD_PER_MTOK = float(os.environ.get("OUTPUT_USD_PER_MTOK", _output))

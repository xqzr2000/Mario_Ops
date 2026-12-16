# Mario_OpenAI

A general-purpose vision model playing Super Mario Bros. 1-1 from raw
screenshots, with no training, no checkpoint, and no gradient anywhere.

The point is comparison. Same level, same 7-action `SIMPLE_MOVEMENT`
space, same MP4 output format as `Mario_AWS` — so "how far did it get"
means the same thing for both agents.

```
NES emulator
    │
    ▼  up to 3 recent RGB screens (env.unwrapped.screen)
    │
    ├──────────────► captured every 4th frame → run.mp4
    │
    ▼  3x nearest-neighbour upscale → PNG → base64
OpenAI vision model  +  telemetry (x, y, timer, Δx, stuck counter)
    │
    ▼  {"plan": [{"action": 3, "frames": 30}, {"action": 4, "frames": 24}]}
    │
    ▼  execute until the next observation or risk limit
NES emulator
    │
    └──── repeat
```

## Best Gameplays

None of my tests has reached the flag yet. This fancy models (GPT-5.6-Sol, GPT-6-Astra) is 
worse than my Colab trained double DQN. 

GPT-5.6-Sol:

https://github.com/user-attachments/assets/28c32b6d-6b47-4971-ad3c-2ac57f646826

https://github.com/user-attachments/assets/625fc5e1-e8ac-4326-933e-b3b53b0b1cb8

GPT-6-Astra

https://github.com/user-attachments/assets/2f3948de-bfee-4233-84bc-97b97a61d8dc


https://github.com/user-attachments/assets/1c29cef7-6218-445a-baaf-e754cbf85dcd

## Try GPT-6.3 Astra

In a Codespace, set `OPENAI_API_KEY` as a Codespaces secret. From the
repository root, run one attempt with the same low reasoning effort,
three-screen history and 80-decision limit as the previous v2 default.

```bash
cd Mario_OpenAI
python openai_play.py
```

The startup line should show `gpt-6.3-astra`. An existing `OPENAI_MODEL`
environment variable overrides the default. To check the emulator, SDK
request format and video output offline, run `python -m unittest test_benchmark test_episode_memory`
from this directory. The tests simulate model replies.

## V3 memory for one life

To try one **paid** game from `Mario_OpenAI`, use the same settings as the
160-decision high-reasoning V2 trial.

```bash
HARNESS_VERSION=3 OPENAI_REASONING_EFFORT=high OPENAI_MAX_OUTPUT_TOKENS=8000 MAX_DECISIONS=160 python openai_play.py
```

Look for `[v3] one life, empty memory, no scripted recovery`. Watch for
`[memory 1]` through `[memory 6]` as Astra chooses what to remember.
Each slot holds up to 180 characters. Astra can leave all six empty,
replace a note or clear one at any decision. Notes can last until the end
of the game, even after the original observations leave the recent history.

Python reports the last 12 executed input segments, including the frame
count, horizontal and vertical displacement, vertical range and how long
A has been held or released. These come from the actual inputs and positions.
Astra gets the same seven buttons/combinations and screenshot history as V2.
It decides whether to experiment and how to interpret movement. V3 supplies
no jump strategies, hidden grounded flag, internal velocity or enemy RAM.

V3 stops at the first death, disables response chaining and automatic landing
waits, and leaves recovery to the model. An invalid plan ends the attempt.
The update travels with the normal controller response, so reflection adds
tokens without a second API call. Updates appear in terminal scrollback.
The runner keeps the notebook in memory, omits it and the raw response from
the trace, and saves the update count as `memory_updates` in `summary.json`.
Every new game starts empty. No previous run files are read.

For repeated independent V3 games, replace `openai_play.py` in the command
above with `benchmark.py --runs 3`. To repeat V2, change `HARNESS_VERSION`
to `2`. Differences between V2 and V3 can reflect changes to the prompt and
recovery behavior as well as memory.

## Compare attempts (V2)

Run these commands from `Mario_OpenAI`. Each command below makes **paid API calls**.
Start with one of them. The first repeats the same setup five times.

```bash
python benchmark.py --runs 5
```

The comparison runs four profiles with one attempt each. It stops each
attempt at the first death, flag or budget limit.

```bash
python benchmark.py --compare --runs 1
```

| Profile | Reasoning | Screens | Response history |
| --- | --- | ---: | --- |
| low-3 | low | 3 | off |
| high-3 | high | 3 | off |
| high-5 | high | 5 | off |
| high-5-memory | high | 5 | chains of 3 calls |

Only the memory profile enables API response storage in this comparison.
Each chain starts fresh after three calls and each game starts with
empty history. The other profiles still receive game telemetry and
the previous action plan.

If your account still has access to the earlier Astra, this adds an
identical low-3 baseline for that model. **Five attempts per profile
means 25 games and up to 2,000 decisions** at the default limit.
Retries and token usage affect the bill.

```bash
python benchmark.py --compare --baseline-model gpt-6-astra --runs 5
```

Compare `median_peak_x`, `best_x`, `past_20s_rate` and `completion_rate`
in `benchmark_*.json`. Peak x includes every emulated step, even if Mario
backs up before he dies. Passing 20 seconds means more than 1,200 NES
frames at 60 Hz. API wait time contributes zero frames. Check
`stop_reason` for budget limits and `successful_runs` for missing trials.
Rates and estimated costs cover completed trials only. A failed attempt
ends that profile and the benchmark exits with a nonzero status after
trying the remaining profiles.

Cost estimates use [Standard short-context pricing](https://developers.openai.com/api/docs/models/gpt-6.3-astra)
with 30-minute cache writes. The previous model retains its historical
rates. For other models, set the four `*_USD_PER_MTOK` variables in
`config.py` through the environment or estimates default to zero.

## Run artifacts

Artifacts land in `runs/run_NNNN/` — gitignored by the repo-root
`.gitignore`, which ignores `runs/` unanchored and `*.mp4` outright.

```
runs/run_0001/
├─ run.mp4        H.264 / yuv420p, plays in a browser
├─ summary.json   model, cost, decisions, peak and final x, game seconds, flag
├─ trace.jsonl    per-decision telemetry and plans, plus raw replies in V2
└─ frames/        sparse annotated PNGs for debugging
```

## Credentials

`OPENAI_API_KEY` only. In a Codespace, set it as a **Codespaces secret**
(Settings → Codespaces → repository secrets) — it arrives as an
environment variable with nothing written to disk. Locally, copy
`.env.example` to `.env`, which the repo-root `.gitignore` already
excludes. Load it in Bash with `set -a; source .env; set +a`.

`OPENAI_MODEL` is **not** a secret. It is a plain config default in
`config.py`, overridable per run, and recorded in `summary.json` so a
result can be traced back to the model that produced it.

## Design decisions worth knowing

**Sequences, not a single held action.** The model returns up to four
`(action, frames)` segments executed back-to-back. "Run right, *then*
jump" is one intention; splitting it across two API calls means the
second screenshot arrives after the jump point has already gone by. Jump
timing is the whole ballgame in Mario, so the plan format has to be able
to express it.

**Frame counts are NES frames.** No `SkipFrame` wrapper here, so one
`env.step()` is one frame at 60 Hz. 30 frames is half a second. Frames
are captured every 4th step and encoded at 15 FPS, which is exactly what
`Mario_AWS/play.py` does and why its video plays at authentic speed.
Capturing every frame and encoding at 15 would give you a 4× slow-motion
clip that reads as a broken emulator.

**The emulator is frozen while we think.** nes-py is synchronous.
Nothing advances between `env.step()` calls, so API latency costs
wall-clock time and zero game state. This is what makes a
two-seconds-per-decision agent viable at all — and why the retry logic
can afford exponential backoff.

**Decision budget.** `MAX_DECISIONS` defaults to 80. The V2 scripted unstick
maneuver takes a decision without an API call. The model sees its remaining
budget, so keep this limit fixed when comparing runs.

**gym 0.25.2, not Gymnasium.** `env.reset()` returns the observation
alone and `env.step()` returns a 4-tuple. Anything written against modern
Gymnasium will break here. `reset()` also yields no `info`, so the loop
takes one NOOP frame to get an `x_pos` for the first prompt.

**PNG, not JPEG.** Mario is about 16 px tall at native resolution. JPEG
ringing smears sprite edges into the sky, and a blurred pixel is the
difference between a Goomba and a brick.

## Configuration

Every knob is an environment variable with a default in `config.py`.
The ones you will actually reach for:

| Variable | Default | Why you would change it |
| --- | --- | --- |
| `HARNESS_VERSION` | `2` | Set to `3` for a single life with editable memory |
| `OPENAI_MODEL` | `gpt-6.3-astra` | Select a model with vision and structured outputs |
| `TEMPORAL_FRAMES` | `3` | Number of recent screens available to the model |
| `STATEFUL_TURNS` | `0` | Enable short response chains in V2, e.g. `3` |
| `OPENAI_REASONING_EFFORT` | `low` | Increase to `high` for harder decisions |
| `OPENAI_MAX_OUTPUT_TOKENS` | `2000` | Includes reasoning tokens. Increase if high effort produces incomplete plans |
| `MAX_DECISIONS` | `80` | Lower it while debugging |
| `SCREEN_UPSCALE` | `3` | `1` sends the native 240×256 screen |
| `STOP_ON_DEATH` | `1` | `0` continues after a death in standalone play. V3 and benchmarks force `1` |

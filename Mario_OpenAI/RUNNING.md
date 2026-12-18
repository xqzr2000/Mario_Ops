# Running Mario_OpenAI

How to reproduce the games in the [README](README.md): offline tests,
one game, a three-game benchmark, the notes on/off switch, the smaller
models, and how a finished round is bundled into `experiments/`.

All play and benchmark commands make **paid API calls**. The tests don't.

## Set up and test

In a Codespace, start here from any folder inside the repository. The tests
use simulated model replies and make **no paid calls**.

```bash
cd "$(git rev-parse --show-toplevel)/Mario_OpenAI"
python -m unittest discover -s tests
```

For live play, give the repository access to an `OPENAI_API_KEY`
**Codespaces secret** and restart the Codespace if you just added it.
Check that the startup line says `gpt-6.3-astra`. An existing
`OPENAI_MODEL` environment variable overrides the default.
All play and benchmark commands below make **paid API calls**.

### One V3 life

This reproduces the settings of Runs 3–6. Model choices can vary between games.

```bash
HARNESS_VERSION=3 OPENAI_REASONING_EFFORT=high \
OPENAI_MAX_OUTPUT_TOKENS=8000 MAX_DECISIONS=160 python openai_play.py
```

Look for `[v3] one life, empty in-game notes, measured movement log, no
scripted recovery` and watch for `[note 1]` through `[note 6]`. Every
change to a note is saved with the decision and NES frame it was made on:
`note_history` and `final_notes` in `summary.json`, and `note_update` on
each row of `trace.jsonl`, which now keeps the raw replies in V3 too. The
notes are still wiped when the game ends; nothing in `runs/` is ever read
back into a later game.

### The same life without in-game notes

`GAME_NOTES=0` keeps everything else about V3, including the measured
movement log, and removes only the notes: their part of the prompt, the
`memory_update` field and the notes list. With `GAME_NOTES=1` (the default)
the request is byte-for-byte the one behind Runs 5 and 6; a test checks it.

```bash
GAME_NOTES=0 HARNESS_VERSION=3 OPENAI_REASONING_EFFORT=high \
OPENAI_MAX_OUTPUT_TOKENS=8000 MAX_DECISIONS=160 python openai_play.py
```

### Smaller vision models: DeepSeek and Z.ai

`MODEL_PROVIDER` switches the same V3 harness to `deepseek` (`deepseek-flash`)
or `zai` (`glm-5.3-flash`). Add `DEEPSEEK_API_KEY` or `ZAI_API_KEY` as a
Codespaces secret first. Both run at their lightest thinking setting (`low`)
through their OpenAI-compatible Chat Completions endpoints. At `max`, DeepSeek
took about 70 seconds per decision against Astra's 4–5, and once spent its
whole output budget thinking without answering. Every call now prints a line
like `speed: 4.8 s, 52 reasoning tokens`, so the setting can be matched to
Astra's pace by measurement. `REASONING_EFFORT=none` turns DeepSeek's thinking
off entirely; GLM-5.3-Flash can't turn it off, so `low` is its lightest
setting. If a provider keeps failing, the game ends as `api error` and is
still saved; bundles leave those games out of the totals.

A Z.ai key only works on the endpoint it was issued for. If Z.ai answers
`401`, set `API_BASE_URL` to match the key: `https://api.z.ai/api/paas/v4/`
(z.ai pay-as-you-go, the default), `https://api.z.ai/api/coding/paas/v4`
(GLM Coding Plan) or `https://open.bigmodel.cn/api/paas/v4/` (bigmodel.cn). They don't
enforce a JSON schema the way OpenAI does, so the harness checks every reply
against the same schema and re-asks once if a reply doesn't fit
(`format_retries` in `summary.json`). The screens, telemetry and prompt are
the same; the only addition is the schema written into the prompt.

```bash
MODEL_PROVIDER=deepseek HARNESS_VERSION=3 MAX_DECISIONS=160 python openai_play.py
REASONING_EFFORT=none MODEL_PROVIDER=deepseek HARNESS_VERSION=3 MAX_DECISIONS=160 python openai_play.py
GAME_NOTES=0 MODEL_PROVIDER=zai HARNESS_VERSION=3 MAX_DECISIONS=160 python openai_play.py
```

### Bundle a round for review

After a round of games, copy them into the repository on a branch of their
own. This pushes `runs/<round>`, prints the results table and a link to open
the pull request. Your checkout isn't switched or changed. Add `--no-push`
to look first.

```bash
python tools/bundle_runs.py --round astra-notes-v1 --runs 7-12
```

The round lands in `experiments/<round>/` with each run's video, summary,
trace and frames, plus `round.json` and `results.md` with totals for each
provider, model and notes setting.

### Repeat the three-game benchmark

```bash
HARNESS_VERSION=3 OPENAI_REASONING_EFFORT=high \
OPENAI_MAX_OUTPUT_TOKENS=8000 MAX_DECISIONS=160 python benchmark.py --runs 3
```

Each life starts fresh. Look for `benchmark_*.json` in the current
directory. The same `GAME_NOTES` and `MODEL_PROVIDER` settings work here,
and the report records both. The README's results used [V3 at 77d2d07](https://github.com/xqzr2000/Mario_Ops/commit/77d2d070553fbd0e38508975fa13455009ecb1f3).
To repeat Run 2, change `HARNESS_VERSION` to `2` in the **one-life**
command. For Run 1, run `python openai_play.py` with the defaults
(V2, low reasoning, 2,000 output tokens and 80 decisions).

## Compare attempts (V2)

Use the default V2 harness in `Mario_OpenAI`. Each command makes **paid API calls**.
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

The V2 `high-5-memory` profile uses API response storage for a short chain.
Each chain starts fresh after three calls and each game starts with
empty history. The other profiles still receive game telemetry and
the previous action plan. V3 uses a separate notebook and does not support
`--compare`.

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
with 30-minute cache writes. The configured Astra 6.3 rates per million tokens are $8 for ordinary
input, $0.40 for cached input, $10 for cache writes and $40 for output.
The previous model retains its historical rates. `deepseek-flash` uses DeepSeek's
peak rates (off-peak is half), so its estimate never undershoots, and
`glm-5.3-flash` uses Z.ai's list rates. For other models, set the four
`*_USD_PER_MTOK` variables in `config.py` through the environment or
estimates default to zero.

## Run artifacts

Each attempt writes to a new folder under `runs/`. Git ignores these folders,
benchmark reports and MP4s, except rounds bundled into `experiments/`.

```
runs/run_0001/
├─ run.mp4        H.264 / yuv420p, plays in a browser
├─ summary.json   provider, model, notes on/off, every note change, cost,
│                 decisions, peak and final x, game seconds, flag
├─ trace.jsonl    per-decision telemetry, plans, raw replies and note changes
└─ frames/        sparse annotated PNGs for debugging
```

## Local credentials

In a local environment with the emulator and SDK installed, copy
`.env.example` to `.env`, fill in `OPENAI_API_KEY` and load it in Bash.
The repository ignores `.env`. Keep it private.

```bash
set -a
source .env
set +a
```

## Configuration

These environment variables override defaults in [config.py](config.py).

| Variable | Default | Why you would change it |
| --- | --- | --- |
| `HARNESS_VERSION` | `2` | Set to `3` for a single life with in-game notes |
| `GAME_NOTES` | `1` | V3 only. `0` removes the in-game notes and keeps everything else |
| `MODEL_PROVIDER` | `openai` | `deepseek` or `zai` for the smaller vision models |
| `MODEL` | per provider | Overrides the model: `gpt-6.3-astra`, `deepseek-flash`, `glm-5.3-flash` |
| `API_BASE_URL` | per provider | Endpoint override, e.g. Z.ai's GLM Coding Plan or bigmodel.cn endpoint |
| `OPENAI_MODEL` | `gpt-6.3-astra` | Older name for `MODEL`; OpenAI only |
| `TEMPORAL_FRAMES` | `3` | Number of recent screens available to the model |
| `STATEFUL_TURNS` | `0` | Enable short response chains in V2, e.g. `3` |
| `REASONING_EFFORT` | `low` | DeepSeek: `none`, `low`, `high`, `max`; Z.ai: `low`, `high`, `max`. `OPENAI_REASONING_EFFORT` still works for OpenAI |
| `MAX_OUTPUT_TOKENS` | `2000` OpenAI, `32000` others | Includes reasoning tokens. `OPENAI_MAX_OUTPUT_TOKENS` still works for OpenAI |
| `MAX_DECISIONS` | `80` | Lower it while debugging |
| `SCREEN_UPSCALE` | `3` | `1` sends the native 256×240 screen |
| `STOP_ON_DEATH` | `1` | `0` continues after a death in standalone play. V3 and benchmarks force `1` |

## Side tools

- [`tools/make_comparison.py`](tools/make_comparison.py) rebuilds the
  side-by-side hero video from [`Mario_Assets/comparison.json`](../Mario_Assets/comparison.json).
  The [Mario_Assets README](../Mario_Assets/README.md) has the commands.
- [`tools/make_v3_loop_svg.py`](tools/make_v3_loop_svg.py) rebuilds
  [`docs/v3_loop.svg`](docs/v3_loop.svg).
- [`tools/astra_budget_test.sh`](tools/astra_budget_test.sh) is an earlier
  six-game check of whether `MAX_DECISIONS` changes how the model plays.
  It isn't behind any result in the README.
- [`gamingagent/`](gamingagent/README.md) is a parked GamingAgent-style
  harness that was never run with a real model.

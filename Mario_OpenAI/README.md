# Mario_OpenAI

**Can Mario learn how to jump in the first ten seconds of a game and use
what he learned before that life ends?**

After watching Astra successfully clear a pit, only to land Mario right next to two Goombas and get him killed, I wanted to give it a chance to learn from its mistake.

I kept all seven controller options and gave it six blank notes, along with a record of what happened after each button press. It could start taking notes immediately, revise its assumptions halfway through the level, and forget everything once the run was over.

GPT-6.3 Astra reached the World 1-1 flag on **Runs 5 and 6**. What caught
my eye in the faster game was a jump that failed. Mario ran off a ledge,
pressed A too late, then recovered on the stairs. [Astra wrote down what
went wrong](#what-astra-wrote-during-one-life) while it was still playing.

Then I tested whether the notes were the reason. In [21 more
games](#did-the-notes-matter-21-more-games) they weren't. Astra reached the
flag about as often without them, and two smaller vision models never
reached it, with or without notes.

[Six attempts](#six-lives-in-world-1-1) · [Results and cost](#results-and-cost) ·
[21 more games](#did-the-notes-matter-21-more-games) ·
[Try it in Codespaces](#try-gpt-63-astra) · [How V3 works](#how-v3-works)

## Six lives in World 1-1

These short loops show the closing seconds of each recording. The emulator
reports `flag_get` on contact, so a winning video ends before the flag
slides down. Times below measure gameplay at 60 frames per second. The
emulator pauses while Astra answers. The full recordings are in
[Mario_Assets](../Mario_Assets/): [Run 1](../Mario_Assets/openai-run1.mp4) ·
[Run 2](../Mario_Assets/openai-run2.mp4) · [Run 3](../Mario_Assets/openai-run3.mp4) ·
[Run 4](../Mario_Assets/openai-run4.mp4) · [Run 5](../Mario_Assets/openai-run5.mp4) ·
[Run 6](../Mario_Assets/openai-run6.mp4).

### Runs 1 and 2 · Where will Mario land?

| Run 1 · V2 low · 10.433 s | Run 2 · V2 high · 12.333 s |
| :--- | :--- |
| ![Mario comes down beside two Goombas](docs/run_1.webp) | ![Mario passes the first pair, then falls from a brick into more enemies](docs/run_2.webp) |
| Mario cleared the gap. By the time Astra spotted the danger at the landing, Mario was almost on top of the two Goombas. | Mario got past that pair. At x = 1,903, Astra thought he was still on a brick. He ran off the edge and pressed A too late. |

For Run 2 I raised the reasoning effort, the output limit and the decision
budget. Mario got 158 pixels farther. I still wanted him to have a way to
remember how a particular jump had played out earlier in the level.

### Runs 3 and 4 · The first two lives with memory

| Run 3 · V3 high · 3.800 s | Run 4 · V3 high · about 9.07 s |
| :--- | :--- |
| ![Mario jumps from a pipe and hits a Goomba between pipes](docs/run_3.webp) | ![Mario clears the pits and lands beside two Goombas](docs/run_4.webp) |
| Astra had already filled all six slots. Mario held A for 15 frames on the jump from a pipe and hit a Goomba. The shortest game of the six. | Mario cleared both early pits, then landed beside the same pair of Goombas as in Run 1. This was the first game of the three-run benchmark. |

**One frame mattered.** In an offline replay of Run 3, holding A for 16
frames instead of 15 turned the collision into a stomp. That was a check
after the game. The live controller never saw the replay, and it doesn't
count as another attempt.

### Runs 5 and 6 · Two flags from two empty notebooks

| Run 5 · V3 high · 20.217 s | Run 6 · V3 high · 19.517 s |
| :--- | :--- |
| ![Mario clears the staircase and reaches the flag on the first winning run](docs/run_5.webp) | ![Mario jumps from the final stairs toward the flag on the faster run](docs/run_6.webp) |
| **First flag.** Mario jumped from a standstill against a tall pipe, held A for 12 frames over each early pit and made it through the stretch where Run 2 ended. | **Second flag.** With the notebook empty again, Mario held A for 9 and 8 frames over those pits. He recovered from a missed jump and finished 42 frames faster. |

Replaying the two winning input logs reproduced both finishes at x = 3,161.
After the initial setup frame, Astra used **only two of the seven choices**
in both games. It held `right+B` to run and switched to `right+A+B` to jump.
At x = 1,943, the two runs held A for 30 and 36 frames respectively.
The same buttons produced very different jumps depending on the timing
and Mario's speed at takeoff.

## What Astra wrote during one life

Here are three entries from **Run 6**, exactly as they appeared in the
terminal. They are Astra's working guesses about the game.

**Decision 19 · Slot 5.** Mario had run into a pipe. His x position barely
changed, but the movement history showed he was climbing.

> From a stationary start against a pipe, holding right+A+B for 16 frames gains 53 px vertically despite zero horizontal progress.

**Decision 21 · Slot 5.** Astra revised the same note at 24 frames and
again at 32, once it could see where Mario landed.

> From stationary against a tall pipe, holding right+A+B for 32 frames gains 64 px and lands on its rim, advancing 8 px horizontally.

**Decision 60 · Slot 1.** Much later, Mario tried to jump after running
off a platform. He was already falling. Astra replaced an early estimate
of running speed with this observation.

> Pressing A after running beyond a platform edge does not initiate a jump. Release A before landing, then press it again once supported.

In that same decision Astra released A for four frames, then pressed it
again. Mario jumped from the first step. At the next staircase, Astra
waited for the landing and jumped with about 18 pixels of platform left.
The log shows how the note and the inputs lined up. It can't tell us
whether Astra would have made the same recovery with an empty slot.

## Results and cost

| Run | Harness | Peak x | Game seconds | Flag | API calls | Input tokens | Output tokens | Est. USD |
| ---: | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| 1 | V2 low | 1,799 | 10.433 | No | 61 | 159,521 | 4,954 | $1.7491 |
| 2 | V2 high | 1,957 | 12.333 | No | 71 | 185,930 | 7,981 | $2.1273 |
| 3 | V3 high | 678 | 3.800 | No | 13 | 36,759 | 2,293 | $0.4499 |
| 4 | V3 high | — | ≈9.07 | No | — | — | — | — |
| 5 | V3 high | 3,161 | 20.217 | **Yes** | 103 | 315,592 | 15,778 | $3.7035 |
| 6 | V3 high | 3,161 | 19.517 | **Yes** | 99 | 307,130 | 15,564 | $3.6125 |

Run 4 has a video and a group result. Its individual log is missing,
so the approximate time comes from the MP4 and dashes mark unknowns.
Run 2 used 72 decisions, including one scripted recovery with no API call.
Input totals include 2,404 cached tokens in each win and zero in the other
logged runs. Costs are estimates using the [rates in config.py](config.py).

**Runs 4–6** were one benchmark with three independent lives. Two reached
the flag, median game time was 19.52 seconds and mean estimated cost was
$2.8910 per life. Only Run 5 exceeded 20 seconds. The faster win is a good
reason to check `completion_rate` alongside `past_20s_rate`.

**Across all six recordings**, V2 finished 0 of 2 and V3 finished 2 of 4,
including the standalone Run 3. This is a small sample. V3 also changed the
prompt, movement history and recovery behavior. Run 1 had a smaller budget.
So I held all of that fixed and changed one thing at a time. That's the
next section.

## Did the notes matter? 21 more games

Runs 5 and 6 had notes, but V3 also changed the prompt, added the movement
log and dropped V2's scripted recovery. So I played three games for each
setup with Astra at the same settings: V3 with notes, V3 without, and V2.
Then I kept V3 and swapped in two smaller vision models, DeepSeek
`deepseek-flash` and Z.ai `glm-5.3-flash`, to see whether the model was
what mattered. Every game started from nothing ([why one game can't help
the next](#can-one-game-help-the-next)).

| Model | Harness | Thinking | Flags | Mean final x | Time per call | Reasoning tokens per call | Cost per game |
| --- | --- | --- | :---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra | V3 + in-game notes | high | **2 of 3** | 2,703 | 5.0 s | 57 | $3.17 |
| GPT-6.3 Astra | V3, notes off | high | **1 of 3** | 1,931 | 4.8 s | 64 | $1.99 |
| GPT-6.3 Astra | V2 | high | **2 of 3** | 2,766 | 3.7 s | 32 | $3.15 |
| `deepseek-flash` | V3 + in-game notes | low | 0 of 3 | 705 | 16.2 s | 3,472 | $0.17 |
| `deepseek-flash` | V3, notes off | low | 0 of 3 | 807 | 9.1 s | 2,165 | $0.09 |
| `glm-5.3-flash` | V3 + in-game notes | low | 0 of 3 | 637 | 4.3 s | 76 | $0.01 |
| `glm-5.3-flash` | V3, notes off | low | 0 of 3 | 1,108 | 4.0 s | 53 | $0.03 |

Time per call is the median of the three games' averages. Reasoning tokens
are averaged over every call in the three games. Costs are the harness's
estimates. Each game's video, summary and decision-by-decision trace are in
[astra-notes-v1](experiments/astra-notes-v1/),
[v2-baseline-v1](experiments/v2-baseline-v1/),
[deepseek-low-v1](experiments/deepseek-low-v1/) and
[glm-low-v1](experiments/glm-low-v1/).

**The notes didn't measurably help.** Two flags in three games with notes
and one without is well within what chance alone produces. They didn't
rescue the smaller models either. GLM's mean final x was lower with notes
than without. In one game (run_0011) DeepSeek changed its notes 54 times,
then ran off the edge of the first pit.

**Neither did the rest of V3.** At the same high settings, V2 reached the
flag in 2 of 3 games. The earlier 0 of 2 was just two games, and Run 1 of
those used low effort and a smaller budget.
V2 also plans in pixels from the screenshots alone ("Pit starts about 51 px
ahead and spans 32 px"), so the movement log wasn't the key. To be fair to
V3, both V2 flags had help from V2's scripted unstick routine, which climbed
the final staircase for Astra in run_0008. V3 has to get itself out.

**The model did.** Astra reached the flag in 5 of 9 games across the three
setups. The two smaller models, on the same V3 harness, reached it 0 of 12
times. Fisher's exact test puts that at p ≈ 0.006. The samples are small,
and pooling Astra's three setups is fair only because they didn't differ.
Thinking time doesn't explain the gap. GLM thought about as much as Astra
per decision, and DeepSeek about 50 times more.

### How long each model thinks

I first ran DeepSeek at its maximum thinking setting. It took about 70
seconds per decision, against Astra's 4–5. Once it spent its whole
32,000-token output budget thinking and never answered. A 20-second level
that takes hours to play isn't a fair comparison, so both smaller models
ran at their lightest setting, `low`. GLM then matched Astra almost exactly.
DeepSeek still wrote thousands of reasoning tokens per decision. Each call
prints `speed: … s, … reasoning tokens`, and every summary records both.

### Where Mario dies

Every model died at the same few places. Astra never found a new way to
die: each of its four deaths was at a spot where another game died too.

| Where | What's there | Deaths in the 21 games |
| --- | --- | --- |
| x ≈ 306–312 | The first Goomba | DeepSeek ×2, GLM ×1 |
| x ≈ 675–683 | The Goomba between the first pipes | Astra ×1, DeepSeek ×2, GLM ×1 |
| x ≈ 789–856 | The tall pipe and the Goombas around it | GLM ×3 |
| x ≈ 1,127 and 1,431 | The first two pits | DeepSeek ×2 |
| x ≈ 1,786–1,792 | A pair of Goombas after the second pit | Astra ×1, GLM ×1 |
| x ≈ 1,955–1,977 | The Goombas below the single brick | Astra ×2 (one in V2) |

The first six games add three more: Run 3 at x = 678, Run 1 at 1,799 and
Run 2 at 1,957. Two of the deaths at the first Goomba had the same cause.
The model rated the risk low, so the harness let Mario run 40–50 frames
without looking, and he ran straight into it. The harness trusts each
model's own risk rating to decide how long to wait before looking again.
That works for Astra but not for models that misjudge the risk.

### What in-game notes are

During one game the model keeps up to six short notes (180 characters each)
about how this level and its controls behave, such as how far a jump
carries or what just killed Mario. It reads them before every decision,
may rewrite one at a time, and loses them all when the game ends. They
aren't "short-term memory", which in machine learning suggests an LSTM,
and they aren't episodic memory, which carries from one game to the next.
The notes never leave the game they were written in.

### Can one game help the next?

No. Every request opens with the same instructions and output schema. The
provider keeps the model's internal working for that shared opening, its KV
cache, so it doesn't have to read it again. That's the `2404 cached` in the
logs. The cache holds only what the model computed from that fixed text,
never what it answered, and the model's weights don't change between games.
Everything that changes (the screenshots, Mario's position, the movement
log, the notes) comes after the shared opening, so none of it is reused.
The logs agree: run_0004 reached the flag with no cached tokens, and
run_0005 died with 4,721.

What Astra carries is limited to one game: the movement log and the
in-game notes, wiped when the game ends. Nothing in `experiments/` is read
back. Games still differ, because of sampling randomness and tiny
floating-point differences between servers. That's why each setting runs
three times.

## Try GPT-6.3 Astra

In a Codespace, start here from any folder inside the repository. The tests
use simulated model replies and make **no paid calls**.

```bash
cd "$(git rev-parse --show-toplevel)/Mario_OpenAI"
python -m unittest test_benchmark test_game_notes test_bundle_runs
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
and the report records both. The results above used [V3 at 77d2d07](https://github.com/xqzr2000/Mario_Ops/commit/77d2d070553fbd0e38508975fa13455009ecb1f3).
To repeat Run 2, change `HARNESS_VERSION` to `2` in the **one-life**
command. For Run 1, run `python openai_play.py` with the defaults
(V2, low reasoning, 2,000 output tokens and 80 decisions).

## How V3 works

The harness is the Python code between the emulator and the model.
It measures what happened, asks for a plan and presses the buttons for
the agreed number of frames. No Mario training run or checkpoint is needed.

![One V3 game. A marker goes round the harness loop three times; each time Astra changes one of six in-game notes, quoted from Run 6. At the flag the result is saved and the notes are wiped.](docs/v3_loop.svg)

The notes in the animation are three real changes from Run 6, word for word. [tools/make_v3_loop_svg.py](tools/make_v3_loop_svg.py) rebuilds it when a newer run has better examples.

**What Astra sees.** The default input includes up to three RGB screens
in chronological order, sampled six NES frames apart. Each 256 × 240
screen is enlarged 3× with nearest-neighbor scaling and sent as a PNG.
The prompt includes coordinates, timer, recent progress, previous plan,
stuck count and remaining decision budget. Astra gets no enemy RAM,
internal velocity or hidden signal telling it Mario is on the ground.

**What the harness measures.** [MovementLog](game_notes.py) keeps
the last 12 executed input segments. Each records the buttons, frame count,
horizontal and vertical displacement, and the range of heights relative to
the start of that segment. It also tracks how long A has been
held or released across decisions. This lets Astra see the difference
between a requested 24-frame press and the 10 frames that actually ran.

**What Astra controls.** The [V3 prompt and schema](openai_agent.py)
offer the same seven `SIMPLE_MOVEMENT` inputs as V2 and the Double DQN.
They are `NOOP`, `right`, `right+A`, `right+B`, `right+A+B`, `A` and `left`.
A is jump and B is run. Astra can combine up to four timed segments in
one response, so it can run to an edge and jump without another API call.
It chooses when to experiment. There is no fixed ten-second practice phase
or built-in library of jumps.

**When to look again.** Astra reports a scene assessment and requests
the next observation. The [runner](openai_play.py) can shorten the plan.
The default limits include 60 frames at low risk, 10 while airborne and
8 at critical risk. One NES frame is one emulator step. After reset, one
`NOOP` step supplies the initial position. The recorder saves every fourth
frame at 15 FPS, which preserves game speed.

**What survives a decision.** With the plan, Astra can write, revise or
clear one of six 180-character slots, or leave them alone. Notes cost
tokens in the same API call. They stay available after the original
screens and measurements roll out of view. V3 disables response chaining,
automatic landing waits and V2's scripted recovery. An invalid plan ends
the attempt. A new life never reads a previous run's files.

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

## Earlier attempts

These are the games I recorded before GPT-6.3 Astra. None of these four
reached the flag. They are separate from the six runs above.

### GPT-5.6 Sol

https://github.com/user-attachments/assets/28c32b6d-6b47-4971-ad3c-2ac57f646826

https://github.com/user-attachments/assets/625fc5e1-e8ac-4326-933e-b3b53b0b1cb8

### GPT-6 Astra

https://github.com/user-attachments/assets/2f3948de-bfee-4233-84bc-97b97a61d8dc

https://github.com/user-attachments/assets/1c29cef7-6218-445a-baaf-e754cbf85dcd

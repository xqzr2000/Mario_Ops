# Mario_OpenAI

**What happens when a general-purpose vision model plays a level that a
small network spent 18 hours learning?**

My [Double DQN](../Mario_Colab/README.md) learned World 1-1 the slow way:
18,800 attempts at the same level. GPT-6.3 Astra has had no Mario-specific
training. It gets screenshots and a few measurements, reasons about each
moment, and has exactly one life. Astra reached the flag in 5 of 9 controlled
games. The way it failed taught me more than the way it won.

[Two ways to play](#two-ways-to-play-world-1-1) ·
[The trap](#the-trap-clear-one-hazard-land-on-the-next) ·
[In-game notes](#in-game-notes) ·
[21 more games](#21-more-games-is-it-the-notes-or-the-model) ·
[Too slow to play live](#too-slow-to-play-live) ·
[Can the Double DQN play live?](#can-the-double-dqn-play-live) ·
[How V3 works](#how-v3-works) ·
[Run it yourself](RUNNING.md)

## Two ways to play World 1-1

https://github.com/user-attachments/assets/9ceef986-0a53-4b0e-8ba7-20a554525b7f

Left: the Double DQN. Middle and right: Astra without and with in-game
notes. Every panel plays at game speed, because the emulator waits while
a model thinks.

| | Double DQN | GPT-6.3 Astra |
| --- | --- | --- |
| Training on this level | about 18 hours, 18,800 games, 4.36M steps | none specific to Mario |
| Size | about 1.7M parameters | a frontier model |
| What it sees | 4 stacked 84×84 grayscale frames | up to 3 full-colour screenshots, plus position, timer and a movement log |
| Buttons | 2: walk right, jump right | all 7 `SIMPLE_MOVEMENT` inputs |
| How it decides | one forward pass, every 4 NES frames | reads, reasons, then plans a few button presses |
| Where its experience lives | in its weights, from every death in training | nowhere. Each game starts from nothing |

The Double DQN can't tell you what a Goomba is. But in 18,800 attempts it
had every chance to die at each trap on this level, and training pushed
what happened there into its weights. Astra can describe every frame, explain
the danger and plan a jump. It has just never played this level.

## The trap: clear one hazard, land on the next

https://github.com/user-attachments/assets/3c28f3c4-fa80-44a6-80b6-ed70e2ea021e

This is Run 1. Astra jumped the Koopa and cleared it, but the jump carried
Mario straight onto two Goombas.

World 1-1 is full of spots like this. Getting past one hazard puts Mario
in the air, and the landing is where the next one is waiting. A player who
has seen the level knows to look past the jump. A player seeing it for the
first time looks at the hazard in front of it. The level wasn't built to
trap anyone, but this plays out like a *Kaizo trap*: get past the hard
part, stop watching, and die on the very next thing. Later games made it a
deliberate style. Chinese players call it 宫崎英高的阴谋 ("Miyazaki's
scheme"), after the FromSoftware director whose games are famous for it.

**Every one of Astra's eight deaths happened this way.** In each game with
a trace, Mario was in the air one decision before he died, with a Goomba
close by. The first four games' videos show the same thing. And they died
in the same three places:

| Where | What's there | Astra's deaths |
| --- | --- | --- |
| x ≈ 678 | A Goomba between the first pipes, met on the way down from a pipe | Run 3, run_0005 |
| x ≈ 1,786–1,799 | Two Goombas just past the second pit | Run 1, Run 4, run_0001 |
| x ≈ 1,955–1,977 | Goombas below the single brick | Run 2, run_0006, run_0007 |

Run 4's log is missing, so its spot comes from the video. The smaller
models died in these places too, and a few earlier ones as well
([below](#where-mario-dies)).

## In-game notes

After Run 1, I wanted to give Astra a way to learn from a mistake while
the game was still going. I first called it in-game memory. The final name
is **in-game notes**. "Short-term memory" makes machine-learning people
think of an LSTM, and "episodic memory" usually means memory that carries
from one game to the next. This one doesn't.

During one game the model keeps up to six short notes, 180 characters each,
about how this level and its controls behave: how far a jump carries, what
just killed Mario. It reads them before every decision, can rewrite one at
a time, and loses all of them when the game ends. The harness also keeps a
measured movement log (the last 12 button segments and how far each one
moved Mario), so the model can check its own guesses.

Here is what Astra wrote in Run 6, one of its two flag games, exactly as
it appeared in the terminal. At decision 21, after Mario got stuck against
a tall pipe:

> From stationary against a tall pipe, holding right+A+B for 32 frames gains 64 px and lands on its rim, advancing 8 px horizontally.

At decision 60, after a jump that didn't happen because Mario had already
run off a ledge:

> Pressing A after running beyond a platform edge does not initiate a jump. Release A before landing, then press it again once supported.

It released A for four frames, pressed it again, and Mario jumped from the
first step. It looked like the notes were the story. They weren't, and the
next section shows why.

## 21 more games: is it the notes or the model?

I played three games for each setup. Astra at the same high settings with
notes, without notes, and on the older V2 harness. Then I kept V3 and swapped in two
smaller vision models, DeepSeek `deepseek-flash` and Z.ai `glm-5.3-flash`.

| Model | Harness | Thinking | Flags | Mean final x | Time per call | Model time per second of play | Cost per game |
| --- | --- | --- | :---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra | V3 + in-game notes | high | **2 of 3** | 2,703 | 5.0 s | 26× | $3.17 |
| GPT-6.3 Astra | V3, notes off | high | **1 of 3** | 1,931 | 4.8 s | 25× | $1.99 |
| GPT-6.3 Astra | V2 | high | **2 of 3** | 2,766 | 3.7 s | 22× | $3.15 |
| `deepseek-flash` | V3 + in-game notes | low | 0 of 3 | 705 | 16.2 s | 117× | $0.17 |
| `deepseek-flash` | V3, notes off | low | 0 of 3 | 807 | 9.1 s | 57× | $0.09 |
| `glm-5.3-flash` | V3 + in-game notes | low | 0 of 3 | 637 | 4.3 s | 18× | $0.01 |
| `glm-5.3-flash` | V3, notes off | low | 0 of 3 | 1,108 | 4.0 s | 22× | $0.03 |

Time per call is the median of the three games' averages. Model time per
second of play is all the time spent waiting on the model, divided by
all the game time played in those three games. Costs are the harness's
estimates. Every game's video, summary and decision-by-decision trace is in
[astra-notes-v1](experiments/astra-notes-v1/),
[v2-baseline-v1](experiments/v2-baseline-v1/),
[deepseek-low-v1](experiments/deepseek-low-v1/) and
[glm-low-v1](experiments/glm-low-v1/).

**The notes didn't matter.** run_0004 reached the flag with no notes at
all. Two flags in three games with notes and one without is well within
what chance alone produces. They didn't rescue the smaller models either:
GLM got less far with notes than without. In run_0011, DeepSeek changed its
notes 54 times, then ran off the edge of the first pit.

**The model did.** Astra reached the flag in 5 of 9 games. The two smaller
models, on the same V3 harness, reached it 0 of 12 times (Fisher's exact
test, p ≈ 0.006). The samples are small, and pooling Astra's three setups is
fair only because they didn't differ. It isn't thinking time either. GLM
used about as many reasoning tokens per decision as Astra, and DeepSeek
used about 50 times more.

### Where Mario dies

| Where | What's there | Deaths in the 21 games |
| --- | --- | --- |
| x ≈ 306–312 | The first Goomba | DeepSeek ×2, GLM ×1 |
| x ≈ 675–683 | The Goomba between the first pipes | Astra ×1, DeepSeek ×2, GLM ×1 |
| x ≈ 789–856 | The tall pipe and the Goombas around it | GLM ×3 |
| x ≈ 1,127 and 1,431 | The first two pits | DeepSeek ×2 |
| x ≈ 1,786–1,792 | Two Goombas past the second pit | Astra ×1, GLM ×1 |
| x ≈ 1,955–1,977 | The Goombas below the single brick | Astra ×2 (one on V2) |

The smaller models also died where Astra never did: at the first Goomba,
in the pits, against the tall pipe. Two of the first-Goomba deaths had the
same cause. The model rated the risk low, so the harness let Mario run
40–50 frames without looking again, and he ran straight into it.

### Can one game help the next?

No. Every request opens with the same instructions and output schema. The
provider keeps the model's internal working for that shared opening, its
KV cache, so it doesn't have to read it again. That's the `2404 cached` in
the logs. The cache holds only what the model computed from that fixed
text, never what it answered, and the model's weights don't change between
games. Everything that changes (the screenshots, Mario's position, the
movement log, the notes) comes after the shared opening, so none of it is
reused. The logs agree: run_0004 reached the flag with no cached tokens,
and run_0005 died with 4,721.

Nothing in `experiments/` is read back. Games still differ, because of
sampling randomness and tiny floating-point differences between servers.
That's why each setting runs three times.

## Too slow to play live

None of these models can play Mario live. The emulator pauses at every
decision and waits for the model's answer. The videos only look smooth
because the pauses aren't recorded.

Every model asked for a new look four to six times per second of game
time, so each decision covers about 0.2 seconds of play. To play live,
every answer would have to come back within about 0.2 seconds. The
fastest setup, Astra on V2, took a median 3.7 seconds per call. In the
table, even the fastest setups waited 18–22 seconds on the model for every
second of play. Astra's flag game run_0002 is 19.6 seconds of
play. It took 8.5 minutes of waiting on the model. DeepSeek's longest game,
run_0011, took almost 30 minutes for 12.6 seconds of play.

Asking less often doesn't fix this. Long plans without looking again are
what walked two of the smaller models into the first Goomba.

This is why I didn't run DeepSeek at its maximum thinking setting. It took
about 70 seconds per decision, and once spent its whole 32,000-token
output budget thinking without answering. Even at `low`, it averaged
thousands of reasoning tokens per decision. GLM at `low` kept pace with
Astra.

## Can the Double DQN play live?

Yes, with a lot of time to spare. I checked the arithmetic instead of
re-recording.

- **Its time budget.** The Double DQN chooses an action every 4 NES frames
  and holds it for those 4 frames. At 60 frames per second, that's one
  decision every 66.7 ms.
- **Its cost per decision.** One forward pass through the network (three
  convolutions and two dense layers, about 1.7M parameters and 9.3M
  multiply-adds) took 0.8 ms in NumPy on two CPU cores of a cloud machine. That's about
  80 times faster than it needs to be.
- **Real training throughput.** In Colab it trained at about 66 steps per
  second, including emulation, a forward pass and a learning update.
  That's 264 NES frames per second, about 4.4 times faster than the game
  runs, even while it was learning.

The recordings weren't paced to a real-time clock, though. The play loop
runs as fast as the emulator allows, and the video is written at game
speed. So this is something it can do, not something I've filmed.

It also isn't flawless. Its flag rate for this checkpoint hasn't been
measured. The recorder keeps the first flag game out of up to five tries,
and the [Colab notes](../Mario_Colab/README.md#what-i-learned-along-the-way)
count its deaths at 15 different spots on the level.
Its flag game took 30.8 seconds of game time, against Astra's 19.6, because
its two buttons don't include run.

## How V3 works

The harness is the Python code between the emulator and the model. It
measures what happened, asks for a plan and presses the buttons for the
agreed number of frames.

![One V3 game. A marker goes round the harness loop three times; each time Astra changes one of six in-game notes, quoted from Run 6. At the flag the result is saved and the notes are wiped.](docs/v3_loop.svg)

The notes in the animation are three real changes from Run 6, word for
word. [tools/make_v3_loop_svg.py](tools/make_v3_loop_svg.py) rebuilds it.

**What the model sees.** Up to three RGB screens, six NES frames apart,
each 256 × 240 enlarged 3× and sent as a PNG. The prompt adds coordinates,
timer, recent progress, the previous plan, a stuck count and the remaining
decision budget. No enemy positions from RAM, no internal velocity, nothing
that tells it Mario is on the ground.

**What the harness measures.** [MovementLog](game_notes.py) keeps the last
12 executed input segments: buttons, frames, how far Mario moved
horizontally and vertically. It also tracks how long A has been held, so
the model can see the difference between a requested 24-frame press and
the 10 frames that actually ran.

**What the model controls.** The same seven inputs as V2: `NOOP`, `right`,
`right+A`, `right+B`, `right+A+B`, `A` and `left` (A is jump, B is run).
It can chain up to four timed segments in one answer, so it can run to an
edge and jump without another call.

**When to look again.** The model rates the scene's risk and asks when to
look next. The [runner](openai_play.py) caps that: 60 frames at low risk,
10 while airborne, 8 at critical risk.

**What survives a decision.** The movement log and the in-game notes. V3
turns off V2's response chaining, its automatic landing waits and its
scripted recovery. A new game never reads a previous game's files.

### Why V2 vs V3 mattered little

V3 changed a lot of things at once. It added the movement log and the
notes, rewrote the prompt to be less prescriptive, and removed V2's
scripted unstick routine. At the same settings, V2 still reached the flag
in 2 of 3 games, and all of Astra's deaths, on either harness, came at the
same few spots.

That makes sense once you look at what a harness can add. It can hand the
model information and catch a few mistakes. It can't add the skill of
reading a screen and timing a jump. Astra already had that skill. On V2
it planned in pixels from the screenshots alone ("Pit starts about 51 px
ahead and spans 32 px"), so the measured movement log mostly told it
things it could already see. The smaller models had the full V3 harness
and still didn't reach the flag.

The harness matters more when the model is weak, and not always in a good
way. V3 trusts the model's own risk rating to decide how long Mario runs
without a new look. That works for Astra, and it's what walked GLM and
DeepSeek into the first Goomba. To be fair to V3, both V2 flags had help
from V2's scripted unstick, which climbed the final staircase for Astra in
run_0008. V3 has to get itself out.

## The first six games

These came before the controlled rounds. Each recording is in
[Mario_Assets](../Mario_Assets/).

| Run | Harness | Peak x | Game seconds | Flag | API calls | Est. USD | Video |
| ---: | --- | ---: | ---: | :---: | ---: | ---: | --- |
| 1 | V2 low | 1,799 | 10.433 | No | 61 | $1.75 | [run 1](../Mario_Assets/openai-run1.mp4) |
| 2 | V2 high | 1,957 | 12.333 | No | 71 | $2.13 | [run 2](../Mario_Assets/openai-run2.mp4) |
| 3 | V3 high | 678 | 3.800 | No | 13 | $0.45 | [run 3](../Mario_Assets/openai-run3.mp4) |
| 4 | V3 high | — | ≈9.07 | No | — | — | [run 4](../Mario_Assets/openai-run4.mp4) |
| 5 | V3 high | 3,161 | 20.217 | **Yes** | 103 | $3.70 | [run 5](../Mario_Assets/openai-run5.mp4) |
| 6 | V3 high | 3,161 | 19.517 | **Yes** | 99 | $3.61 | [run 6](../Mario_Assets/openai-run6.mp4) |

Run 4's log is missing, so its time comes from the video. Run 1 used low
reasoning effort and a smaller budget. Runs 4–6 were one three-game
benchmark.

Two small things stood out. In an offline replay of Run 3, holding A for
16 frames instead of 15 turned the fatal collision into a stomp. And in
both flag games Astra used only two of its seven inputs, `right+B` to run
and `right+A+B` to jump. The same buttons gave very different jumps
depending on timing and speed.

## Earlier attempts

The games I recorded before GPT-6.3 Astra. None reached the flag.

### GPT-5.6 Sol

https://github.com/user-attachments/assets/28c32b6d-6b47-4971-ad3c-2ac57f646826

https://github.com/user-attachments/assets/625fc5e1-e8ac-4326-933e-b3b53b0b1cb8

### GPT-6 Astra

https://github.com/user-attachments/assets/2f3948de-bfee-4233-84bc-97b97a61d8dc

https://github.com/user-attachments/assets/1c29cef7-6218-445a-baaf-e754cbf85dcd

## What's in this folder

[RUNNING.md](RUNNING.md) has the commands: offline tests, one game, the
benchmark, the notes switch, the smaller models and the configuration.

```text
Mario_OpenAI/
├─ openai_play.py     one game, V2 or V3
├─ benchmark.py       repeated games and their totals
├─ openai_agent.py    prompts, reply schema and model calls
├─ game_notes.py      MovementLog and GameNotes
├─ config.py          every setting, each overridable by an environment variable
├─ video_utils.py     MP4s and annotated frames
├─ tests/             offline tests, no paid calls
├─ tools/             bundling rounds, the comparison video, the V3 diagram
├─ experiments/       all 21 controlled games: video, summary, trace
├─ docs/              the V3 diagram and the Run 1 still
└─ gamingagent/       a parked GamingAgent-style harness, not behind any result
```

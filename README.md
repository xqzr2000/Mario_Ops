# Mario_Ops

*Russell's favourite, 心头好，so many first-times with this project.*

> **Complete — December 2026.** I've called Mario_Ops done. This repo keeps
> the code, runs and videos. Why I stopped here, and what each stage taught
> me, is in my reflection:
> [**Mario_Ops — So Many First Times**](https://github.com/xqzr2000/Russell-Study-ML/blob/main/Project_Reflections/Mario_Ops.md).

## Same level, three Marios

https://github.com/user-attachments/assets/9ceef986-0a53-4b0e-8ba7-20a554525b7f

On the left is the Double DQN I trained for 18 hours in Colab. The other two
are GPT-6.3 Astra, a general-purpose vision model with no Mario-specific
training, playing its first and only life.

Astra writes two kinds of notes, and both come from how it plays. Each
decision is a fresh API call: Astra gets the newest screenshots and a few
measurements, answers in JSON, and keeps nothing afterwards. Every answer
must include a one-line **decision note**, its read of the scene and its
plan, such as *"Mario is rising above the first pipe. Extend the running
jump to clear the Goomba…"* (run_0002, decision 11). That note is logged
for me and never sent back. The **in-game notes** in the band under the
right-hand panel are the only lessons that carry from one decision to the
next. The harness gives Astra six slots of 180 characters, puts them into
every prompt and wipes them when the game ends. They are plain words
because the model answers in text, and text is what the harness passes
back to it. The middle panel is the same model with the in-game notes
switched off.

The two players work in very different ways:

| | Double DQN (left) | GPT-6.3 Astra (middle and right) |
|---|---|---|
| **Sees** | The last 4 frames, grayscale, 84×84, stacked so it can see motion | The newest 3 colour screenshots, 6 NES frames apart, plus measurements, the movement log and (if on) the in-game notes |
| **Works out** | A CNN gives each of the 7 (or 2) inputs a **Q-value**: its estimate of the future reward for pressing it now | A vision-language model thinks briefly in hidden reasoning tokens |
| **Answers with** | The input with the highest Q-value | A **structured JSON answer**: text held to a fixed schema, much like a tool call. It holds a risk rating, the decision note, a plan of up to 4 timed inputs and when to look again |
| **Decides** | Every 4 NES frames, 15 times per second of game time. [**Fast enough to play live**](Mario_OpenAI/README.md#can-the-double-dqn-play-live): one decision takes about 0.8 ms of its 66.7 ms budget | Once per plan, which can cover up to 90 frames (1.5 s), though in practice it looked again 4 to 6 times a second. Each call takes about 5 s while the emulator waits. [**Too slow to play live**](Mario_OpenAI/README.md#too-slow-to-play-live): that would need an answer in about 0.2 s |
| **Learned Mario from** | 18 hours of training in Colab | Nothing Mario-specific |

I built Mario_OpenAI as a harness project, and I was sure the in-game notes
were what let a vision model reach the flag. The experiments said otherwise:
neither the harness changes nor the notes made the difference.

**What 21 controlled games showed:**

- **A general-purpose model can finish World 1-1 on its first life.** Astra
  reached the flag in **5 of 9** games.
- **My harness changes made no measurable difference.** The older V2 harness,
  V3 with in-game notes and V3 without them each reached the flag 2, 2 and 1
  times out of 3.
- **The model did.** On the same harness, two smaller vision models reached
  the flag **0 of 12** times (Fisher's exact test, p ≈ 0.006). One of them
  thought at Astra's pace, the other for far longer.
  [The full results](Mario_OpenAI/README.md#21-more-games-is-it-the-notes-or-the-model)
  show where every Mario died and what each game cost.

## How I got here

Before training anything, I wanted to understand what a Double DQN actually
does when it plays Mario. [My study notes](https://github.com/xqzr2000/Russell-Study-ML/blob/main/understanding_Mario_first_half.ipynb)
walk through it from the emulator up: why the controller is cut from 256
button combinations to seven, how each screen becomes a stack of four small
grayscale frames, the CNN that turns them into a Q-value for every input,
why there are two networks and what makes it *double*, and how the agent
remembers its moves and learns from them.

Then I trained one in [Google Colab](Mario_Colab/README.md) to play Super
Mario Bros. 1-1. Next I wanted to run the same training from a browser in
GitHub Codespaces and see how far I could scale it on
[AWS](Mario_AWS/README.md), with up to 64 parallel environments.

That led to a different question. How far could a general-purpose vision
model get on its first life, with screenshots, a few game measurements
and no Mario training run? [Mario_OpenAI](Mario_OpenAI/README.md) is where
I tried it. The emulator pauses for every API call, so the videos play at
game speed even when the model takes its time.

I used to wonder whether Astra could stay alive for 20 seconds. Then it
reached the flag twice in a row, in 20.217 and 19.517 seconds of game time.
I'd given it six blank notes to write down what it learned during one life,
and I was sure that was why. So I ran it again with the notes switched off,
then with two smaller models. That's how this README got its new opening.


## Try it in the cloud

Fork this repo, give it a star if you like it, and pick a starting point.
For Codespaces, open **Code → Codespaces → Create codespace on main**.
The [dev container](.devcontainer/devcontainer.json) includes the emulator,
Python dependencies and AWS CLI.

### Let Astra play one life

Add `OPENAI_API_KEY` as a Codespaces secret for this repository. This
command uses the **paid** V3 settings behind the flags. A full game to the
flag costs about $3.60–4.10. Usage varies.

```bash
cd "$(git rev-parse --show-toplevel)/Mario_OpenAI"
HARNESS_VERSION=3 OPENAI_REASONING_EFFORT=high \
OPENAI_MAX_OUTPUT_TOKENS=8000 MAX_DECISIONS=160 python openai_play.py
```

[Run the offline tests or repeat the benchmark](Mario_OpenAI/RUNNING.md).
To see both projects in the Codespaces Explorer, choose **File → Open Workspace
from File** and open [Mario_Ops.code-workspace](Mario_Ops.code-workspace)
at the repository root. Codespaces opens in `Mario_AWS` by default.

### Train a Double DQN in Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/Mario_Ops/blob/main/Mario_Colab/Mario_Colab.ipynb)

Follow the notebook from top to bottom. To skip the grind, download my
[trained checkpoint](https://github.com/xqzr2000/Mario_Ops/releases/tag/colab-ddqn-v1)
and follow the [Colab guide](Mario_Colab/README.md#use-my-trained-checkpoint).

### Test training in Codespaces

Run a 20-episode test with two environments. Allow about five minutes.

```bash
cd "$(git rev-parse --show-toplevel)/Mario_AWS"
N_ENVS=2 NUM_EPISODES=20 BURNIN=5 LOG_EVERY_EPISODES=5 \
EVAL_EVERY_EPISODES=10 EVAL_EPISODES=5 python train.py
```

### Scale up on AWS

Follow the [AWS guide](Mario_AWS/README.md) to run parallel training on a
64-vCPU EC2 instance. AWS usage charges apply.

# Mario_Ops

*Russell's favourite, 心头好，so many first-times with this project.*

## Astra got the flag. Twice in a row.

<p align="center">
  <img src="Mario_OpenAI/docs/run_6.webp" width="384" alt="Run 6, Mario climbs the last staircase and jumps toward the flagpole in World 1-1">
  <br>
  <strong>Run 6 · GPT-6.3 Astra · World 1-1 · 19.517 seconds of game time</strong>
  <br>
  <a href="Mario_OpenAI/README.md#six-lives-in-world-1-1">See all six attempts</a>
</p>

I used to wonder whether Astra could stay alive for 20 seconds. On the fastest
run here, the game was already over by then. Mario had reached the flag.

Watching the earlier attempts, I kept thinking about where Mario **landed**.
He could clear a pit beautifully and come down right on a Goomba. Could he
figure out, in the first few seconds of a game, how long to hold the jump
button and use that knowledge later?

For V3 I kept the same seven controller choices and gave Astra six blank
notes. It could write down what happened after a jump and change its mind
later. Every life started with an empty notebook, including the one right
after the first win.

**Run 5 took 20.217 game seconds. Run 6 was 42 frames faster.** These were
the last two games in a three-game benchmark. The [experiment notes](Mario_OpenAI/README.md)
show the misses too, along with what Astra wrote, how the controller works
and what each game cost.

## How I got here

I started in [Google Colab](Mario_Colab/README.md), training a Double DQN to
play Super Mario Bros. 1-1. Then I wanted to run the same training from a
browser in GitHub Codespaces and see how far I could scale it on
[AWS](Mario_AWS/README.md), with up to 64 parallel environments.

That led to a different question. How far could a general-purpose vision
model get on its first life, with screenshots, a few game measurements
and no Mario training run? [Mario_OpenAI](Mario_OpenAI/README.md) is where
I tried it. The emulator pauses for every API call, so the videos play at
game speed even when the model takes its time.

### Earlier gameplay

https://github.com/user-attachments/assets/e7f3d31f-e5ba-4efe-8907-3ec280b51ac4

## Try it in the cloud

Fork this repo, give it a star if you like it, and pick a starting point.
For Codespaces, open **Code → Codespaces → Create codespace on main**.
The [dev container](.devcontainer/devcontainer.json) includes the emulator,
Python dependencies and AWS CLI.

### Let Astra play one life

Add `OPENAI_API_KEY` as a Codespaces secret for this repository. This
command uses the **paid** V3 settings from the two wins, which cost an
estimated $3.70 and $3.61. Usage varies.

```bash
cd "$(git rev-parse --show-toplevel)/Mario_OpenAI"
HARNESS_VERSION=3 OPENAI_REASONING_EFFORT=high \
OPENAI_MAX_OUTPUT_TOKENS=8000 MAX_DECISIONS=160 python openai_play.py
```

[Run the offline tests or repeat the benchmark](Mario_OpenAI/README.md#try-gpt-63-astra).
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

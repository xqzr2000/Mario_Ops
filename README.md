# Mario_Ops

*Russell's favourite, 心头好，so many first-times with this project.*

## Same level, three Marios

<p align="center">
  <a href="Mario_Assets/comparison.mp4"><img src="Mario_Assets/comparison.png" alt="Three panels of World 1-1 at the same moment of game time: a Double DQN reaches the flag at 30.8 s, GPT-6.3 Astra without in-game notes at 20.7 s and Astra with in-game notes at 19.6 s"></a>
  <br>
  <a href="Mario_Assets/comparison.mp4"><strong>Watch the comparison</strong></a> · all three play at game speed, frame for frame
</p>

<table>
  <tr>
    <td align="center"><a href="Mario_Assets/ddqn.mp4"><img src="Mario_Assets/ddqn.png" width="260" alt="Double DQN reaching the flag"></a><br><sub>Double DQN · 18 h of training</sub></td>
    <td align="center"><a href="Mario_Assets/astra-notes-off.mp4"><img src="Mario_Assets/astra-notes-off.png" width="260" alt="Astra without in-game notes reaching the flag"></a><br><sub>Astra, no in-game notes</sub></td>
    <td align="center"><a href="Mario_Assets/astra-notes-on.mp4"><img src="Mario_Assets/astra-notes-on.png" width="260" alt="Astra with in-game notes reaching the flag"></a><br><sub>Astra + in-game notes</sub></td>
  </tr>
</table>

On the left is the Double DQN I trained for 18 hours in Colab. The other two
are GPT-6.3 Astra, a general-purpose vision model with no Mario-specific
training, playing its first and only life. I expected the notes to be
the story. They weren't. **What 21 controlled games showed:**

- **A general-purpose model can finish World 1-1 on its first life.** Astra
  reached the flag in **5 of 9** games.
- **My harness changes made no measurable difference.** The older V2 harness,
  V3 with in-game notes and V3 without them reached the flag 2, 2 and 1 times
  out of 3.
- **The model did.** On the same harness, two smaller vision models reached
  the flag **0 of 12** times (Fisher's exact test, p ≈ 0.006). One of them
  thought at Astra's pace, the other for far longer.
  [The full results](Mario_OpenAI/README.md#did-the-notes-matter-21-more-games)
  show where every Mario died and what each game cost.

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

I used to wonder whether Astra could stay alive for 20 seconds. Then it
reached the flag twice in a row, in 20.217 and 19.517 seconds of game time.
I'd given it six blank notes to write down what it learned during one life,
and I was sure that was why. So I ran it again with the notes switched off,
then with two smaller models. That's how this README got its new opening.

### Earlier gameplay

https://github.com/user-attachments/assets/e7f3d31f-e5ba-4efe-8907-3ec280b51ac4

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

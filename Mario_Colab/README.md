# Mario_Colab

*Chapter 1 of Mario_Ops. Where it all started: my first reinforcement learning agent, my first real PyTorch, and the first time I watched something I trained reach the flag.*

https://github.com/user-attachments/assets/a138d76e-3090-42cc-b34b-74d2c89e1114

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/Mario_Ops/blob/main/Mario_Colab/Mario_Colab.ipynb)

## How it started

I began with the PyTorch tutorial
[Train a Mario-playing RL Agent](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html).
I wanted to learn PyTorch, and I wanted something I could watch learn.
A Double DQN that sees only pixels and slowly works out World 1-1 was exactly that.

The tutorial code ran, but it never really learned. With its exploration
schedule, Mario stays more than 90% random for millions of steps. The replay
buffer kept eating Colab's RAM until the kernel died, and every disconnect
threw away hours of training. Most of this notebook is the result of fixing those problems one at a time,
in a browser, on a T4 GPU.

The checkpoint you can download below took about **18 hours** of training,
chained across several Colab sessions through Google Drive. The video above
was recorded from it on 14 July 2026. That was the first time Mario got to the
flag on something I had trained myself.

## What I learned along the way

- **The action list is part of the checkpoint.** I cut the controller down to
  two buttons: *walk right* and *jump right*. That's enough for 1-1 and makes
  learning much easier. It also means the network's last layer has exactly two
  outputs, so this checkpoint won't load into the 7-action agent in
  [Mario_AWS](../Mario_AWS/README.md).
- **Gamma decides how far ahead Mario thinks.** At γ = 0.9 he plans about two-thirds of a
  second ahead. He is a good reactor, jumping the Goomba he can see. But he
  can't plan a running start for a wide gap, and his deaths were spread over
  15 different spots on the level. That is why the AWS lineage moved to
  γ = 0.99.
- **Exploration has to actually finish.** I made epsilon decay 10× faster than in the tutorial
  (0.9999975 per step, with a floor of 0.05), so Mario stops acting randomly after about 0.9M steps
  rather than about 9M.
- **Evaluate with a tiny bit of randomness.** A purely greedy Mario once pushed
  against a pipe for 2,005 steps until the level timer ran out. Evaluation
  uses ε = 0.02 to break deadlocks like that.
- **Memory management was the real bug.** A replay buffer built from a
  `deque` of arrays fragmented the heap until Colab killed the kernel. The fix
  was a preallocated `uint8` ring buffer of 80,000 transitions, with a fixed
  size from the first step. It's paired with a RAM watchdog that saves a
  checkpoint before the OS can kill the process.
- **Google Drive turns short sessions into one long run.** Training stops itself
  cleanly at 9.5 hours, before Colab's 10-hour background-execution cutoff.
  It writes a rolling checkpoint and a separate best-so-far checkpoint, then
  picks up exactly where it left off next session.
- **The GPU was never the bottleneck.** Training ran at about 66 steps per
  second, and the T4 sat about 95% idle. Mario was waiting on the NES emulator
  running on a CPU core, not on the neural network. This finding shaped
  everything that came next. More GPU wouldn't help. More CPU simulation
  would, and that's what [Mario_AWS](../Mario_AWS/README.md) is built for.

## Run it

Open the notebook with the badge above, choose a GPU runtime, and work
from top to bottom. The first cell pins `numpy<2` and `gym==0.25.2`. The
emulator packages predate NumPy 2, so **restart the session after the install
cell**, then run the rest.

A free Colab T4 is enough to set up, watch the agent learn, and record
gameplay. Long training runs are built around Colab Pro's background execution:
each session runs for up to 9.5 hours and resumes from Drive.

### Use my trained checkpoint

Download [`mario_net_best.chkpt`](https://github.com/xqzr2000/Mario_Ops/releases/tag/colab-ddqn-v1)
from the release page. It was trained for about 18 hours:

| | |
| --- | --- |
| Episodes | 18,800 |
| Environment steps | 4,360,352 |
| Exploration rate | 0.05 (already at the floor) |
| Best eval mean reward | 3021.3 |
| Lineage | 2 actions, γ = 0.9 |

**Option A: just play and record (no training).**

1. Upload `mario_net_best.chkpt` to `/content/drive/MyDrive/mario_rl/checkpoints/`.
   **Keep the filename as it is.**
2. Run the setup cell, restart, then run the imports, environment, wrapper and
   `MarioNet` cells.
3. Skip the training cell.
4. Run **Record gameplay to Google Drive**.

A few minutes later there's an `.mp4` in your Drive. The recorder tries up to
five episodes and stops early on a flag run.

**Option B: continue training from it.**

1. Upload it to the same folder **renamed to `mario_net.chkpt`**.
2. Run every cell in order, including the training cell.

The rename matters. `load()` only resumes from `mario_net.chkpt`, the rolling
checkpoint. `mario_net_best.chkpt` is the protected best-so-far copy that only
evaluation writes. To get both behaviours, upload the file twice under both
names. Training then resumes from it, and `best_eval = 3021.3` carries forward,
so a new "best" is saved only if it genuinely beats mine.

### What lands in your Drive

```text
/content/drive/MyDrive/mario_rl/checkpoints/
├─ mario_net.chkpt          # rolling checkpoint, what training resumes from
├─ mario_net_best.chkpt     # best eval mean, what the recorder plays
├─ log                      # appended across sessions
├─ reward_plot.jpg
├─ length_plot.jpg
├─ loss_plot.jpg
├─ q_plot.jpg
└─ mario_play_*.mp4         # recorded gameplay, FLAG in the name on a finish
```

## What's in this folder

```text
Mario_Colab/
├─ Mario_Colab.ipynb   # the whole project: setup, environment, agent, training, recording
└─ README.md           # this page
```

The trained checkpoint lives on the
[release page](https://github.com/xqzr2000/Mario_Ops/releases/tag/colab-ddqn-v1)
rather than in the repository, so cloning stays fast.

## Where it went next

- [Mario_AWS](../Mario_AWS/README.md): the same Double DQN, rebuilt as a
  containerized training job that runs many emulators in parallel on EC2.
- [Mario_OpenAI](../Mario_OpenAI/README.md): no training at all. A
  general-purpose vision model plays from screenshots, with a short notebook of its own that lasts
  for one game, and it reaches the flag.

## Credits

The notebook builds on
[Train a Mario-playing RL Agent](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)
by [Yuansong Feng](https://github.com/YuansongFeng),
[Suraj Subramanian](https://github.com/suraj813),
[Howard Wang](https://github.com/hw26) and
[Steven Guo](https://github.com/GuoYuzhang)
([original code](https://github.com/yuansongFeng/MadMario/)).

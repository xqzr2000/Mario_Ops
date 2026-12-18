# Mario_Assets

Videos and stills for the README hero: the same World 1-1, three Marios,
all at game speed. Every panel's recording holds one frame per 4 NES frames
at 15 fps, so the panels line up frame for frame. The pauses while a model
thinks never show up in a video.

| File | What it is |
| --- | --- |
| `comparison.mp4` | Double DQN · Astra without in-game notes · Astra with notes, side by side. Finished panels freeze with a `FLAG` or `DIED` badge; Astra's notes appear the moment she writes them. 1584×906, 32.8 s |
| `comparison.png` | Poster: every panel finished |
| `ddqn.png`, `astra-notes-off.png`, `astra-notes-on.png` | One still per panel at its decisive moment, with a play icon |
| `ddqn.mp4`, `astra-notes-off.mp4`, `astra-notes-on.mp4` | Each panel on its own |

The Astra panels show each arm's fastest flag from round
[`astra-notes-v1`](../Mario_OpenAI/experiments/astra-notes-v1/): run 4 (notes
off, 1 of 3 flags) and run 2 (notes on, 2 of 3 flags). The same rule picks
both, and the stat line under each panel covers all three runs of its arm.

## Rebuild

`comparison.json` is the spec. The DDQN recording lives on the
[`colab-ddqn-v1`](https://github.com/xqzr2000/Mario_Ops/releases/tag/colab-ddqn-v1)
release, so download it first (it is git-ignored here):

```bash
cd "$(git rev-parse --show-toplevel)/Mario_Assets"
gh release download colab-ddqn-v1 -p Colab_FLAG_20260714.mp4
pip install pillow
python ../Mario_OpenAI/tools/make_comparison.py comparison.json --stills 5,12,end   # check first
python ../Mario_OpenAI/tools/make_comparison.py comparison.json                     # then encode once
```

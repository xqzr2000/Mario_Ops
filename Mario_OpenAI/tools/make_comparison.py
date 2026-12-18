#!/usr/bin/env python3
"""Build the README comparison video, its thumbnails and per-panel videos.

Same level, several Marios, all at game speed. Every recording in this repo
holds one frame per 4 NES frames and plays at 15 fps, so frame k of every
panel is the same moment of game time (NES frame 4*(k+1)). API pauses never
show up in the video.

    python tools/make_comparison.py docs/comparison.json --stills 5,12,end
    python tools/make_comparison.py docs/comparison.json          # encode

--stills writes a few PNGs and encodes nothing; look at those first, then
run the encode once. Outputs (paths in the spec are relative to the spec):

    comparison.mp4                       the panels side by side
    thumbs/comparison.png                poster: every panel finished
    thumbs/<slug>.png                    one still per panel, decisive moment
    thumbs/<slug>.mp4                    one panel alone (with "singles": true)

The spec is JSON. A panel is either a run folder (run.mp4 + summary.json, as
written by openai_play.py and copied by bundle_runs.py) or a bare video:

    {
      "output": "comparison.mp4",
      "thumbnails": "thumbs",
      "singles": true,
      "notes_panel": 2,
      "panels": [
        {"slug": "ddqn", "title": "Double DQN", "subtitle": "18 h of training",
         "video": "Colab_FLAG_20260714.mp4", "result": "flag",
         "stat": "Colab · best checkpoint"},
        {"slug": "astra-no-notes", "title": "Astra, no in-game notes",
         "subtitle": "General-purpose model · no Mario-specific training",
         "run": "../experiments/astra-notes-v1/run_0010",
         "stat": "0 of 3 runs finished"},
        ...
      ]
    }

Panel keys: slug, title, subtitle, stat, accent ("#rrggbb"), and either run or
video. For a bare video give result ("flag" | "died" | "stopped") and,
optionally, final_x and seconds. For a run these come from summary.json, and
the in-game notes come from its note_history. thumb_at ("end" or seconds)
picks the still; the default is the last frame.

Needs numpy, opencv, Pillow and ffmpeg. Pillow is not in the dev image:
`pip install pillow` once. Nothing here calls a model API.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - message for the Codespace
    sys.exit("make_comparison.py needs Pillow: pip install pillow")

NES_W, NES_H = 256, 240
SCALE = 2                      # nearest-neighbour: one NES pixel = 2x2
PW, PH = NES_W * SCALE, NES_H * SCALE
MARGIN, GAP = 12, 12
TOP_H, LABEL_H, STAT_H = 48, 64, 34
NOTES_HEAD_H, NOTE_PAD, NOTE_LINE_H, NOTE_GAP = 50, 10, 21, 8
BADGE_Y = PH - 54              # on the ground bricks, clear of Mario and the HUD
SLOTS, NOTE_CHARS = 6, 180

BG = (17, 20, 24)
PANEL_BG = (28, 32, 38)
TEXT = (232, 234, 237)
DIM = (150, 160, 172)
FLAG_C = (46, 158, 91)
DIED_C = (201, 64, 64)
STOP_C = (120, 128, 140)
HILITE = (242, 201, 76)
DEFAULT_ACCENTS = [(91, 141, 239), (150, 160, 172), (242, 201, 76),
                   (180, 120, 230), (90, 200, 200)]

FONT_DIRS = [
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/dejavu",
    "/Library/Fonts",
]


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [Path(d) / name for d in FONT_DIRS]
    try:
        import matplotlib  # bundles DejaVu
        candidates.append(Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / name)
    except ImportError:
        pass
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


F_TITLE = font(22, bold=True)
F_SUB = font(15)
F_STAT = font(15)
F_CLOCK = font(22, bold=True)
F_SMALL = font(14)
F_NOTE = font(15)
F_NOTE_B = font(15, bold=True)
F_HEAD = font(16, bold=True)
F_BADGE = font(20, bold=True)


def hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------------ panels

@dataclass
class Panel:
    slug: str
    title: str
    subtitle: str
    stat: str
    accent: tuple[int, int, int]
    frames: list            # RGB uint8 NES-size frames
    result: str             # flag | died | stopped
    final_x: int | None
    seconds: float
    notes: list | None      # note_history events, or None (no notes shown)
    thumb_index: int
    badge: np.ndarray | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return len(self.frames)

    def badge_text(self) -> str:
        secs = f"{self.seconds:.1f} s"
        if self.result == "flag":
            return f"FLAG · {secs}"
        word = "DIED" if self.result == "died" else "STOPPED"
        if self.final_x is not None:
            return f"{word} · x {self.final_x:,} · {secs}"
        return f"{word} · {secs}"


def read_frames(path: Path) -> list:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if bgr.shape[:2] != (NES_H, NES_W):
            bgr = cv2.resize(bgr, (NES_W, NES_H), interpolation=cv2.INTER_NEAREST)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {path}")
    return frames


def result_from_summary(summary: dict) -> str:
    if summary.get("flag_get"):
        return "flag"
    if "died" in str(summary.get("stop_reason", "")):
        return "died"
    return "stopped"


def load_panel(spec: dict, base: Path, index: int, nes_per_frame: int, fps: int) -> Panel:
    summary: dict = {}
    if "run" in spec:
        run_dir = (base / spec["run"]).resolve()
        video = run_dir / "run.mp4"
        with open(run_dir / "summary.json", encoding="utf-8") as f:
            summary = json.load(f)
        if summary.get("capture_every_n_frames", nes_per_frame) != nes_per_frame:
            raise SystemExit(f"{run_dir}: captured every {summary['capture_every_n_frames']} "
                             f"NES frames, the comparison expects {nes_per_frame}")
        if summary.get("video_fps", fps) != fps:
            raise SystemExit(f"{run_dir}: {summary['video_fps']} fps, expected {fps}")
    elif "video" in spec:
        video = (base / spec["video"]).resolve()
    else:
        raise SystemExit(f"panel {index}: give 'run' or 'video'")

    frames = read_frames(video)
    result = spec.get("result") or (result_from_summary(summary) if summary else "stopped")
    if result not in ("flag", "died", "stopped"):
        raise SystemExit(f"panel {index}: result must be flag, died or stopped")
    seconds = spec.get("seconds") or summary.get("game_seconds") or len(frames) * nes_per_frame / 60
    notes = None
    if summary.get("game_notes"):
        notes = summary.get("note_history", [])
    elif "note_history" in spec:
        notes = spec["note_history"]

    thumb_at = spec.get("thumb_at", "end")
    if thumb_at == "end":
        thumb_index = len(frames) - 1
    else:
        thumb_index = min(len(frames) - 1, max(0, round(float(thumb_at) * fps)))

    accent = spec.get("accent")
    return Panel(
        slug=spec.get("slug") or f"panel{index + 1}",
        title=spec.get("title", ""),
        subtitle=spec.get("subtitle", ""),
        stat=spec.get("stat", ""),
        accent=hex_rgb(accent) if accent else DEFAULT_ACCENTS[index % len(DEFAULT_ACCENTS)],
        frames=frames,
        result=result,
        final_x=spec.get("final_x", summary.get("final_x_position")),
        seconds=float(seconds),
        notes=notes,
        thumb_index=thumb_index,
    )


# ------------------------------------------------------------- in-game notes

def note_video_frame(event: dict, nes_per_frame: int) -> int:
    """First video frame that shows this change. Frame k = NES frame npf*(k+1)."""
    nes = event.get("nes_frame") or 0
    return max(0, -(-int(nes) // nes_per_frame) - 1)


def notes_at(events: list, t: int, nes_per_frame: int) -> tuple[dict, dict, int]:
    """Notes as they stand at video frame t, the newest change per slot, and the count."""
    notes: dict[int, str] = {}
    latest: dict[int, tuple[int, str]] = {}
    count = 0
    for ev in events:
        at = note_video_frame(ev, nes_per_frame)
        if at > t:
            break
        slot = int(ev["slot"])
        if ev.get("text"):
            notes[slot] = ev["text"]
        else:
            notes.pop(slot, None)
        latest[slot] = (at, ev.get("change", "write"))
        count += 1
    return notes, latest, count


def wrap(text: str, fnt, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for w in words:
        trial = f"{line} {w}".strip()
        if fnt.getlength(trial) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines or [""]


# ------------------------------------------------------------------ layout

@dataclass
class Layout:
    W: int
    H: int
    panel_x: list[int]
    panel_y: int
    label_y: int
    stat_y: int
    notes_y: int | None
    note_cols: int
    note_col_w: int
    note_row_h: int


def make_layout(panels: list[Panel], notes_panel: int | None) -> Layout:
    n = len(panels)
    W = MARGIN * 2 + n * PW + (n - 1) * GAP
    label_y = TOP_H
    panel_y = label_y + LABEL_H
    stat_y = panel_y + PH + 6
    H = stat_y + STAT_H
    notes_y = None
    cols = 2 if W >= 1000 else 1
    col_w = (W - 2 * MARGIN - (cols - 1) * GAP) // cols
    row_h = 0
    if notes_panel is not None:
        events = panels[notes_panel].notes or []
        text_w = col_w - 2 * NOTE_PAD - 34
        lines = max([len(wrap(e.get("text") or "", F_NOTE, text_w)) for e in events] + [1])
        row_h = 2 * NOTE_PAD + lines * NOTE_LINE_H
        rows = -(-SLOTS // cols)
        notes_y = H + 4
        H = notes_y + NOTES_HEAD_H + rows * row_h + (rows - 1) * NOTE_GAP + MARGIN
    H += MARGIN // 2
    H += H % 2
    xs = [MARGIN + i * (PW + GAP) for i in range(n)]
    return Layout(W, H, xs, panel_y, label_y, stat_y, notes_y, cols, col_w, row_h)


# --------------------------------------------------------------- drawing

def to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


def draw_static(panels: list[Panel], lay: Layout, notes_panel: int | None, heading: str) -> np.ndarray:
    img = Image.new("RGB", (lay.W, lay.H), BG)
    d = ImageDraw.Draw(img)
    wide = lay.W >= 1000
    if wide:  # a single panel has no room beside the clock
        d.text((MARGIN, TOP_H // 2), heading, font=F_SMALL, fill=DIM, anchor="lm")
    for p, x in zip(panels, lay.panel_x):
        d.rectangle([x, lay.label_y + 4, x + PW - 1, lay.label_y + 8], fill=p.accent)
        d.text((x, lay.label_y + 14), p.title, font=F_TITLE, fill=TEXT)
        d.text((x, lay.label_y + 42), p.subtitle, font=F_SUB, fill=DIM)
        d.rectangle([x - 2, lay.panel_y - 2, x + PW + 1, lay.panel_y + PH + 1], outline=p.accent, width=2)
        if p.stat:
            d.text((x, lay.stat_y + STAT_H // 2 - 2), p.stat, font=F_STAT, fill=DIM, anchor="lm")
    if notes_panel is not None:
        p = panels[notes_panel]
        x0 = MARGIN
        y0 = lay.notes_y
        d.rectangle([x0, y0 + 2, x0 + 4, y0 + 40], fill=p.accent)
        title = f"In-game notes · {p.title}" if wide else "In-game notes"
        sub = ("Six slots, 180 characters each, written by the model during this game "
               "and wiped when it ends." if wide else "Six slots · wiped when the game ends")
        d.text((x0 + 14, y0 + 2), title, font=F_HEAD, fill=TEXT)
        d.text((x0 + 14, y0 + 24), sub, font=F_SMALL, fill=DIM)
    return to_np(img)


def render_badge(p: Panel) -> np.ndarray:
    """RGBA badge, drawn once per panel."""
    text = p.badge_text()
    color = {"flag": FLAG_C, "died": DIED_C}.get(p.result, STOP_C)
    tw = int(F_BADGE.getlength(text))
    w, h, s = tw + 36, 40, 4                     # supersample the rounded box only
    big = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))
    ImageDraw.Draw(big).rounded_rectangle([0, 0, w * s - 1, h * s - 1], radius=10 * s,
                                          fill=color + (240,))
    img = big.resize((w, h), Image.LANCZOS)
    ImageDraw.Draw(img).text((w // 2, h // 2), text, font=F_BADGE, fill=(255, 255, 255, 255),
                             anchor="mm")
    return np.asarray(img, dtype=np.uint8)


def blend_rgba(dst: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    region = dst[y:y + h, x:x + w]
    alpha = rgba[:, :, 3:4].astype(np.uint16)
    region[:] = ((rgba[:, :, :3].astype(np.uint16) * alpha
                  + region.astype(np.uint16) * (255 - alpha)) // 255).astype(np.uint8)


def render_clock(seconds: float, width: int) -> np.ndarray:
    img = Image.new("RGB", (width, TOP_H), BG)
    d = ImageDraw.Draw(img)
    # fixed left edge so the label does not shift as the digits change
    x = (width - F_CLOCK.getlength("game time  000.0 s")) // 2
    d.text((x, TOP_H // 2), f"game time  {seconds:.1f} s", font=F_CLOCK, fill=TEXT, anchor="lm")
    return to_np(img)


def render_notes(p: Panel, lay: Layout, t: int, npf: int, fade: int) -> np.ndarray:
    rows = -(-SLOTS // lay.note_cols)
    band_h = rows * lay.note_row_h + (rows - 1) * NOTE_GAP
    w = lay.W - 2 * MARGIN
    img = Image.new("RGB", (w, band_h), BG)
    d = ImageDraw.Draw(img)
    notes, latest, count = notes_at(p.notes or [], t, npf)
    text_w = lay.note_col_w - 2 * NOTE_PAD - 34
    for slot in range(1, SLOTS + 1):
        col, row = (slot - 1) // rows, (slot - 1) % rows
        x = col * (lay.note_col_w + GAP)
        y = row * (lay.note_row_h + NOTE_GAP)
        fill = PANEL_BG
        tag = None
        if slot in latest:
            at, change = latest[slot]
            age = t - at
            if age < fade:
                a = 1.0 - age / fade
                fill = tuple(int(PANEL_BG[i] + (HILITE[i] * 0.45 - PANEL_BG[i]) * a) for i in range(3))
                tag = {"write": "new", "revise": "revised", "clear": "cleared"}.get(change, change)
        d.rounded_rectangle([x, y, x + lay.note_col_w - 1, y + lay.note_row_h - 1], radius=6, fill=fill)
        d.text((x + NOTE_PAD + 4, y + NOTE_PAD), str(slot), font=F_NOTE_B,
               fill=HILITE if tag else DIM)
        tx = x + NOTE_PAD + 30
        if slot in notes:
            for i, line in enumerate(wrap(notes[slot], F_NOTE, text_w)):
                d.text((tx, y + NOTE_PAD + i * NOTE_LINE_H), line, font=F_NOTE, fill=TEXT)
        else:
            d.text((tx, y + NOTE_PAD), "empty", font=F_NOTE, fill=(90, 98, 108))
        if tag:
            d.text((x + lay.note_col_w - NOTE_PAD, y + lay.note_row_h - NOTE_PAD), tag,
                   font=F_SMALL, fill=HILITE, anchor="rs")
    return to_np(img)


def render_counter(count: int) -> np.ndarray:
    w, h = 220, 24
    img = Image.new("RGB", (w, h), BG)
    ImageDraw.Draw(img).text((w, h // 2), f"{count} change{'s' * (count != 1)} so far",
                             font=F_SMALL, fill=DIM, anchor="rm")
    return to_np(img)


class Renderer:
    def __init__(self, panels: list[Panel], notes_panel: int | None, npf: int, fps: int,
                 hold_s: float, heading: str):
        self.panels, self.notes_panel, self.npf, self.fps = panels, notes_panel, npf, fps
        self.lay = make_layout(panels, notes_panel)
        self.static = draw_static(panels, self.lay, notes_panel, heading)
        for p in panels:
            p.badge = render_badge(p)
        self.last_finish = max(p.n for p in panels) - 1
        self.total = self.last_finish + 1 + round(hold_s * fps)
        self.fade = round(1.5 * fps)
        self._notes_cache: tuple | None = None

    def frame(self, t: int, force_end: bool = False) -> np.ndarray:
        lay = self.lay
        out = self.static.copy()
        clock_t = min(t, self.last_finish)
        clock = render_clock((clock_t + 1) * self.npf / 60, 360)
        cx = (lay.W - clock.shape[1]) // 2
        out[0:TOP_H, cx:cx + clock.shape[1]] = clock
        for p, x in zip(self.panels, lay.panel_x):
            idx = p.n - 1 if force_end else min(t, p.n - 1)
            done = force_end or t >= p.n - 1
            big = cv2.resize(p.frames[idx], (PW, PH), interpolation=cv2.INTER_NEAREST)
            if done:
                big = cv2.convertScaleAbs(big, alpha=0.72)
            out[lay.panel_y:lay.panel_y + PH, x:x + PW] = big
            if done:
                bh, bw = p.badge.shape[:2]
                blend_rgba(out, p.badge, x + (PW - bw) // 2, lay.panel_y + BADGE_Y)
        if self.notes_panel is not None:
            p = self.panels[self.notes_panel]
            nt = p.n - 1 if force_end else min(t, p.n - 1)
            _, latest, count = notes_at(p.notes or [], nt, self.npf)
            fading = any(nt - at < self.fade for at, _ in latest.values())
            key = (count, nt if fading else -1)
            if self._notes_cache is None or self._notes_cache[0] != key:
                self._notes_cache = (key, render_notes(p, lay, nt, self.npf, self.fade),
                                     render_counter(count))
            _, band, counter = self._notes_cache
            y = lay.notes_y + NOTES_HEAD_H
            out[y:y + band.shape[0], MARGIN:MARGIN + band.shape[1]] = band
            cx = lay.W - MARGIN - counter.shape[1]
            out[lay.notes_y + 2:lay.notes_y + 2 + counter.shape[0], cx:cx + counter.shape[1]] = counter
        return out


# --------------------------------------------------------------- outputs

def encode(renderer: Renderer, path: Path, fps: int, preset: str, crf: int) -> None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found")
    path.parent.mkdir(parents=True, exist_ok=True)
    lay = renderer.lay
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{lay.W}x{lay.H}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
           "-tune", "animation", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in range(renderer.total):
        proc.stdin.write(renderer.frame(t).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg failed")
    mb = path.stat().st_size / 1e6
    print(f"{path}  {lay.W}x{lay.H}  {renderer.total} frames  "
          f"{renderer.total / fps:.1f} s  {mb:.1f} MB")


def save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    print(path)


def play_icon(size: int = 64) -> np.ndarray:
    s = 4
    img = Image.new("RGBA", (size * s, size * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([0, 0, size * s - 1, size * s - 1], fill=(0, 0, 0, 170))
    c, r = size * s / 2, size * s * 0.22
    d.polygon([(c - r * 0.7, c - r), (c - r * 0.7, c + r), (c + r, c)], fill=(255, 255, 255, 235))
    return np.asarray(img.resize((size, size), Image.LANCZOS), dtype=np.uint8)


def thumbnail(panel: Panel, npf: int) -> np.ndarray:
    """Label bar + the decisive frame at 2x + badge + a play icon."""
    w = PW + 2 * MARGIN
    img = Image.new("RGB", (w, LABEL_H + PH + MARGIN), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([MARGIN, 4, MARGIN + PW - 1, 8], fill=panel.accent)
    d.text((MARGIN, 14), panel.title, font=F_TITLE, fill=TEXT)
    d.text((MARGIN, 42), panel.subtitle, font=F_SUB, fill=DIM)
    arr = to_np(img)
    big = cv2.resize(panel.frames[panel.thumb_index], (PW, PH), interpolation=cv2.INTER_NEAREST)
    arr[LABEL_H:LABEL_H + PH, MARGIN:MARGIN + PW] = big
    bh, bw = panel.badge.shape[:2]
    blend_rgba(arr, panel.badge, MARGIN + (PW - bw) // 2, LABEL_H + BADGE_Y)
    icon = play_icon()
    blend_rgba(arr, icon, MARGIN + PW - icon.shape[1] - 16, LABEL_H + 84)  # sky, under TIME
    return arr


def parse_times(spec: str, fps: int, total: int) -> list[tuple[str, int, bool]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part == "end":
            out.append(("end", total - 1, True))
        else:
            t = min(total - 1, max(0, round(float(part) * fps)))
            out.append((part.replace(".", "_") + "s", t, False))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("spec", type=Path)
    ap.add_argument("--stills", help="comma list of game seconds or 'end'; writes PNGs, no encode")
    ap.add_argument("--preset", default="veryfast")
    ap.add_argument("--crf", type=int, default=18)
    args = ap.parse_args(argv)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    base = args.spec.resolve().parent
    fps = int(spec.get("fps", 15))
    npf = int(spec.get("nes_frames_per_video_frame", 4))
    hold = float(spec.get("hold_after_last_finish_s", 2.0))
    heading = spec.get("heading", "World 1-1 · all panels at game speed")
    panels = [load_panel(p, base, i, npf, fps) for i, p in enumerate(spec["panels"])]
    notes_panel = spec.get("notes_panel")
    if notes_panel is not None and panels[notes_panel].notes is None:
        print(f"note: panel {notes_panel} has no in-game notes; notes band left out")
        notes_panel = None

    output = (base / spec.get("output", "comparison.mp4")).resolve()
    thumbs = (base / spec.get("thumbnails", "thumbs")).resolve()
    renderer = Renderer(panels, notes_panel, npf, fps, hold, heading)

    if args.stills:
        for name, t, end in parse_times(args.stills, fps, renderer.total):
            save_png(renderer.frame(t, force_end=end), output.parent / f"{output.stem}_still_{name}.png")
        return

    encode(renderer, output, fps, args.preset, args.crf)
    save_png(renderer.frame(renderer.total - 1, force_end=True), thumbs / f"{output.stem}.png")
    for p in panels:
        save_png(thumbnail(p, npf), thumbs / f"{p.slug}.png")
    if spec.get("singles"):
        for i, p in enumerate(panels):
            single = Renderer([p], 0 if i == notes_panel else None, npf, fps, hold, heading)
            encode(single, thumbs / f"{p.slug}.mp4", fps, args.preset, args.crf)


if __name__ == "__main__":
    main()

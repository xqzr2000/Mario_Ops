"""Offline tests for tools/make_comparison.py. No model API, no emulator.

    python -m unittest tests.test_make_comparison  (from Mario_OpenAI)

Skipped when Pillow is missing (it is not in the dev image).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
try:
    import make_comparison as mc
except SystemExit:  # Pillow missing
    mc = None


def write_video(path: Path, n: int, shade: int) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (256, 240))
    for i in range(n):
        frame = np.full((240, 256, 3), shade, np.uint8)
        frame[:, i % 256] = 255
        w.write(frame)
    w.release()


@unittest.skipIf(mc is None, "Pillow not installed")
class TestTiming(unittest.TestCase):
    def test_note_frame_matches_capture(self):
        # Frame k is captured at NES frame 4*(k+1): NES 4 -> frame 0, 5..8 -> frame 1.
        self.assertEqual(mc.note_video_frame({"nes_frame": 4}, 4), 0)
        self.assertEqual(mc.note_video_frame({"nes_frame": 5}, 4), 1)
        self.assertEqual(mc.note_video_frame({"nes_frame": 8}, 4), 1)
        self.assertEqual(mc.note_video_frame({"nes_frame": None}, 4), 0)

    def test_notes_replay_write_revise_clear(self):
        events = [
            {"nes_frame": 40, "slot": 1, "change": "write", "text": "a"},
            {"nes_frame": 80, "slot": 1, "change": "revise", "text": "b"},
            {"nes_frame": 120, "slot": 1, "change": "clear", "text": ""},
        ]
        self.assertEqual(mc.notes_at(events, 8, 4)[0], {})
        self.assertEqual(mc.notes_at(events, 9, 4)[0], {1: "a"})
        self.assertEqual(mc.notes_at(events, 19, 4)[0], {1: "b"})
        notes, latest, count = mc.notes_at(events, 29, 4)
        self.assertEqual((notes, latest[1][1], count), ({}, "clear", 3))

    def test_badge_text(self):
        p = mc.Panel("s", "t", "", "", (0, 0, 0), [None] * 3, "died", 1957, 12.3, None, 2)
        self.assertEqual(p.badge_text(), "DIED · x 1,957 · 12.3 s")
        p.result = "flag"
        self.assertEqual(p.badge_text(), "FLAG · 12.3 s")


@unittest.skipIf(mc is None, "Pillow not installed")
class TestRender(unittest.TestCase):
    def test_three_panels_freeze_and_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_video(tmp / "a.mp4", 30, 40)
            run = tmp / "run_0001"
            run.mkdir()
            write_video(run / "run.mp4", 20, 80)
            (run / "summary.json").write_text(json.dumps({
                "game_notes": True, "flag_get": False, "stop_reason": "died",
                "final_x_position": 700, "game_seconds": 1.333,
                "video_fps": 15, "capture_every_n_frames": 4,
                "note_history": [{"nes_frame": 20, "slot": 3, "change": "write",
                                  "text": "a note " * 20}],
            }))
            panels = [
                mc.load_panel({"video": "a.mp4", "result": "flag"}, tmp, 0, 4, 15),
                mc.load_panel({"run": "run_0001"}, tmp, 1, 4, 15),
            ]
            self.assertEqual(panels[1].result, "died")
            self.assertEqual(len(panels[1].notes), 1)
            r = mc.Renderer(panels, 1, 4, 15, 2.0, "test")
            self.assertEqual(r.total, 30 + 30)           # longest panel + 2 s hold
            lay = r.lay
            self.assertEqual((lay.W % 2, lay.H % 2), (0, 0))
            f = r.frame(25)
            self.assertEqual(f.shape, (lay.H, lay.W, 3))
            # panel 2 ended at frame 19: frozen, so frames 25 and 40 match there
            x = lay.panel_x[1]
            sl = (slice(lay.panel_y, lay.panel_y + mc.PH), slice(x, x + mc.PW))
            self.assertTrue(np.array_equal(f[sl], r.frame(40)[sl]))

    def test_rejects_other_capture_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = tmp / "r"
            run.mkdir()
            write_video(run / "run.mp4", 5, 10)
            (run / "summary.json").write_text(json.dumps({"capture_every_n_frames": 2}))
            with self.assertRaises(SystemExit):
                mc.load_panel({"run": "r"}, tmp, 0, 4, 15)


if __name__ == "__main__":
    unittest.main()

"""One life's measured movement and model-authored notes. No file I/O."""

from collections import deque

SLOTS = 6
NOTE_CHARS = 180

UPDATE_SCHEMA = {
    "anyOf": [
        {"type": "null"},
        {
            "type": "object",
            "properties": {
                "slot": {"type": "integer", "enum": list(range(1, SLOTS + 1))},
                "text": {"type": "string"},
            },
            "required": ["slot", "text"],
            "additionalProperties": False,
        },
    ]
}


class EpisodeMemory:
    def __init__(self):
        self.notes: dict[int, str] = {}
        self.recent: deque[str] = deque(maxlen=12)
        self.updates = 0
        self.a_held = False
        self.a_frames = 0

    def record(self, decision: int, action: str, positions: list[tuple[int, int]]) -> None:
        """Positions include the point before this input, then one per executed frame."""
        frames = len(positions) - 1
        if frames <= 0:
            return
        held = "A" in action.split("+")
        self.a_frames = self.a_frames + frames if held == self.a_held else frames
        self.a_held = held
        x0, y0 = positions[0]
        x, y = positions[-1]
        heights = [py - y0 for _, py in positions]
        self.recent.append(
            f"d{decision} {action} {frames}f dx={x - x0:+d} dy={y - y0:+d} "
            f"dy_range=[{min(heights):+d},{max(heights):+d}]"
        )

    def update(self, change: dict | None) -> None:
        if change is None:
            return
        slot, text = change["slot"], change["text"]
        if type(slot) is not int or not 1 <= slot <= SLOTS or not isinstance(text, str):
            raise ValueError("invalid memory update")
        text = " ".join(text.split())[:NOTE_CHARS]
        if text == self.notes.get(slot, ""):
            return
        if text:
            self.notes[slot] = text
        else:
            del self.notes[slot]
        self.updates += 1
        print(f"  [memory {slot}] {text or '(cleared)'}", flush=True)

    def context(self) -> str:
        lines = [
            "Executed inputs this life (oldest first, f=frames, pixels, +y up).",
            "Each range is relative to the start of that input segment.",
        ]
        lines.extend(self.recent or ["(none)"])
        if self.a_frames:
            state = "held" if self.a_held else "released"
            lines.append(f"A {state} for {self.a_frames}f")
        lines.append("Your tentative notes this life:")
        lines.extend(f"{slot}. {text}" for slot, text in sorted(self.notes.items()))
        if not self.notes:
            lines.append("(empty)")
        return "\n".join(lines)

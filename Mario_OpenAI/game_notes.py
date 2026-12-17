"""One game's measured movement log and the model's own in-game notes. No file I/O.

Two separate things live here, because the V3 ablation switches off only one:

* MovementLog -- what the harness MEASURED: the last 12 executed input
  segments with their displacement, and how long A has been held. Always on
  in V3; it is part of what the model observes.
* GameNotes   -- what the model WROTE: up to six short notes it can write,
  revise or clear during one game. Switched off with GAME_NOTES=0.

Both are created fresh for every game and never saved to read back later,
so nothing carries from one game to the next. GameNotes keeps a history of
every change so the run's summary can show what was written and when.

The name is deliberate. "Short-term memory" suggests LSTM, and in agent
research it usually means the context window; "episodic memory" means
memory carried ACROSS episodes, the opposite of this. These are notes the
model keeps during one game.
"""

from collections import deque

SLOTS = 6
NOTE_CHARS = 180

# The API field keeps its original name, memory_update, so that the
# with-notes condition sends exactly the schema used by the two V3 flag runs.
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


class MovementLog:
    """Measured results of the inputs executed this game."""

    def __init__(self):
        self.recent: deque[str] = deque(maxlen=12)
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

    def context(self) -> str:
        lines = [
            "Executed inputs this life (oldest first, f=frames, pixels, +y up).",
            "Each range is relative to the start of that input segment.",
        ]
        lines.extend(self.recent or ["(none)"])
        if self.a_frames:
            state = "held" if self.a_held else "released"
            lines.append(f"A {state} for {self.a_frames}f")
        return "\n".join(lines)


class GameNotes:
    """Up to SLOTS model-authored notes that last for one game."""

    def __init__(self):
        self.notes: dict[int, str] = {}
        self.updates = 0
        self.history: list[dict] = []

    @staticmethod
    def check(change: dict | None) -> None:
        """Raise ValueError for an unusable update, before anything changes."""
        if change is None:
            return
        if not isinstance(change, dict):
            raise ValueError("invalid note update")
        slot, text = change.get("slot"), change.get("text")
        if type(slot) is not int or not 1 <= slot <= SLOTS or not isinstance(text, str):
            raise ValueError("invalid note update")

    def update(
        self,
        change: dict | None,
        decision: int | None = None,
        nes_frame: int | None = None,
    ) -> dict | None:
        """Apply one change. Returns the logged event, or None if nothing changed."""
        self.check(change)
        if change is None:
            return None
        slot = change["slot"]
        text = " ".join(change["text"].split())[:NOTE_CHARS]
        before = self.notes.get(slot, "")
        if text == before:
            return None
        if text:
            self.notes[slot] = text
        else:
            del self.notes[slot]
        self.updates += 1
        event = {
            "decision": decision,
            "nes_frame": nes_frame,
            "slot": slot,
            "change": "clear" if not text else ("revise" if before else "write"),
            "text": text,
        }
        self.history.append(event)
        print(f"  [note {slot}] {text or '(cleared)'}", flush=True)
        return event

    def snapshot(self) -> dict[str, str]:
        return {str(slot): text for slot, text in sorted(self.notes.items())}

    def context(self) -> str:
        lines = ["Your tentative notes this life:"]
        lines.extend(f"{slot}. {text}" for slot, text in sorted(self.notes.items()))
        if not self.notes:
            lines.append("(empty)")
        return "\n".join(lines)

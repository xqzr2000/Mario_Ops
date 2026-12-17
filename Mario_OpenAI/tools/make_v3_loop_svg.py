#!/usr/bin/env python3
"""Build docs/v3_loop.svg: one V3 game as an animated loop with in-game notes.

    python tools/make_v3_loop_svg.py            # writes docs/v3_loop.svg

Left: the harness loop. A red marker steps through it three times, then
reaches the flag. Right: the six note slots. On each pass Astra changes one
note, quoted exactly from Run 6, and at the end of the game they are wiped.

The SVG uses only CSS animation (no script), so it plays where GitHub shows
it as an image. It follows the reader's light/dark preference and stands
still, showing the notes, when reduced motion is requested.

To show notes from a newer run, edit NOTE_CHANGES (keep the wording exact)
and run this again.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent.parent / "docs" / "v3_loop.svg"

# Quoted exactly from the terminal output of Run 6 (see the README section
# "What Astra wrote during one life"). One change per pass round the loop.
NOTE_CHANGES = [
    {"slot": 5, "label": "decision 19 · slot 5 written",
     "text": "From a stationary start against a pipe, holding right+A+B for 16 frames "
             "gains 53 px vertically despite zero horizontal progress."},
    {"slot": 5, "label": "later · slot 5 revised",
     "text": "From stationary against a tall pipe, holding right+A+B for 32 frames "
             "gains 64 px and lands on its rim, advancing 8 px horizontally."},
    {"slot": 1, "label": "decision 60 · slot 1 written",
     "text": "Pressing A after running beyond a platform edge does not initiate a jump. "
             "Release A before landing, then press it again once supported."},
]
TOTAL_CHANGES_IN_RUN = 9  # Run 6's note_updates

W, H = 880, 620
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'

# ------------------------------------------------------------------ layout
BOX_X, BOX_W = 64, 372
RAIL_X = 32          # the "No" loop runs up this rail
PIP_X = BOX_X        # the marker rides the boxes' left edge
STEPS = {            # key: (y, height, title, subtitle)
    "A": (64, 48, "Start one game", "six empty in-game notes"),
    "B": (140, 54, "Read screens, position and timer", "plus the measured movement log"),
    "C": (222, 54, "Astra returns a plan", "and, if it wants, one note change"),
    "D": (304, 54, "Apply the note change", "and cap the plan by risk"),
    "E": (386, 54, "Press the buttons", "and measure movement every frame"),
    "F": (468, 48, "Flag, death or budget limit?", ""),
    "G": (548, 48, "Save the result", "and wipe the notes"),
}


def cy(key: str) -> float:
    y, h, *_ = STEPS[key]
    return y + h / 2


PANEL_X, PANEL_W = 476, 380
SLOT_X = PANEL_X + 16
SLOT_W = PANEL_W - 32
TEXT_X = SLOT_X + 34
WRAP = 52            # characters per line at 11.5 px
LINE_H = 15
SLOT_TOP = 122


def slot_heights() -> dict[int, int]:
    tall = {c["slot"] for c in NOTE_CHANGES}
    lines = max(len(textwrap.wrap(c["text"], WRAP)) for c in NOTE_CHANGES)
    return {s: (14 + lines * LINE_H if s in tall else 28) for s in range(1, 7)}


def slot_tops() -> dict[int, int]:
    tops, y = {}, SLOT_TOP
    for s, h in slot_heights().items():
        tops[s] = y
        y += h + 8
    return tops


# ---------------------------------------------------------------- timeline
# (step, seconds). Three passes round the loop, one note change on each D.
TIMELINE: list[tuple[str, float]] = [("A", 1.0)]
for i in range(3):
    TIMELINE += [("B", 0.7), ("C", 0.8), ("D", 1.0), ("E", 0.7), ("F", 0.6)]
    if i < 2:
        TIMELINE += [("back", 0.5)]
TIMELINE += [("G", 1.4), ("hold", 2.2)]
T = round(sum(d for _, d in TIMELINE), 2)


def windows() -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    t = 0.0
    for step, d in TIMELINE:
        out.setdefault(step, []).append((t, t + d))
        t += d
    return out


WIN = windows()
D_TIMES = [start + 0.35 for start, _ in WIN["D"]]   # when each note lands
WIPE_AT = WIN["G"][0][0] + 0.7
END_PLAY = WIN["hold"][0][0]


def pct(t: float) -> str:
    return f"{100 * max(0.0, min(t, T)) / T:.3f}%"


def opacity_keyframes(name: str, spans: list[tuple[float, float]], fade: float = 0.15,
                      on: float = 1.0) -> str:
    """Visible (opacity `on`) during each span, 0 otherwise."""
    pts = [(0.0, 0.0)]
    for a, b in spans:
        a2, b2 = max(a, 0.0), min(b, T)
        pts += [(max(a2 - fade, 0.0), 0.0), (a2, on), (max(b2 - fade, a2), on), (b2, 0.0)]
    pts.append((T, 0.0))
    pts.sort(key=lambda p: p[0])
    frames = "".join(f"{pct(t)}{{opacity:{v}}}" for t, v in pts)
    return f"@keyframes {name}{{{frames}}}"


def pip_keyframes() -> str:
    """The marker: down the boxes' left edge, back up the rail on 'No'."""
    pts: list[tuple[float, float, float]] = []
    for (step, d), (start, end) in zip(TIMELINE, _starts()):
        if step in STEPS:
            pts += [(start + 0.2, PIP_X, cy(step)), (end, PIP_X, cy(step))]
        elif step == "back":
            third = d / 3
            pts += [(start + third, RAIL_X, cy("F")), (start + 2 * third, RAIL_X, cy("B")),
                    (end, PIP_X, cy("B"))]
        elif step == "hold":
            pts += [(end, PIP_X, cy("G"))]
    pts.insert(0, (0.0, PIP_X, cy("A")))
    frames = "".join(f"{pct(t)}{{transform:translate({x}px,{y}px)}}" for t, x, y in pts)
    return f"@keyframes pip{{{frames}}}"


def _starts():
    t = 0.0
    for _, d in TIMELINE:
        yield (t, t + d)
        t += d


# ----------------------------------------------------------------- drawing
def text(x, y, s, cls, anchor="start", extra=""):
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}"{extra}>{escape(s)}</text>'


def build() -> str:
    css: list[str] = []
    body: list[str] = []
    heights, tops = slot_heights(), slot_tops()

    # Connectors between steps, then the loop rail.
    mid = BOX_X + BOX_W / 2
    order = ["A", "B", "C", "D", "E", "F", "G"]
    for a, b in zip(order, order[1:]):
        y1 = STEPS[a][0] + STEPS[a][1]
        y2 = STEPS[b][0]
        body.append(f'<line x1="{mid}" y1="{y1}" x2="{mid}" y2="{y2 - 2}" class="edge" marker-end="url(#arrow)"/>')
    body.append(text(mid + 10, STEPS["G"][0] - 12, "Yes", "lab"))
    rail = (f'<path d="M{BOX_X} {cy("F")} H{RAIL_X} V{cy("B")} H{BOX_X - 2}" '
            f'class="edge" fill="none" marker-end="url(#arrow)"/>')
    body.append(rail)
    body.append(text(RAIL_X - 6, (cy("B") + cy("F")) / 2, "No", "lab", "middle",
                     f' transform="rotate(-90 {RAIL_X - 6} {(cy("B") + cy("F")) / 2})"'))

    # Steps: base box, an animated highlight overlay, then the words.
    spans = WIN
    for key, (y, h, title, sub) in STEPS.items():
        shape = "step"
        if key == "F":
            c = 12
            pts = (f"{BOX_X + c},{y} {BOX_X + BOX_W - c},{y} {BOX_X + BOX_W},{y + h / 2} "
                   f"{BOX_X + BOX_W - c},{y + h} {BOX_X + c},{y + h} {BOX_X},{y + h / 2}")
            body.append(f'<polygon points="{pts}" class="{shape}"/>')
            body.append(f'<polygon points="{pts}" class="hl" id="hl{key}"/>')
        else:
            body.append(f'<rect x="{BOX_X}" y="{y}" width="{BOX_W}" height="{h}" rx="8" class="{shape}"/>')
            hl_cls = "hl flag" if key == "G" else "hl"
            body.append(f'<rect x="{BOX_X}" y="{y}" width="{BOX_W}" height="{h}" rx="8" class="{hl_cls}" id="hl{key}"/>')
        if sub:
            body.append(text(mid, y + h / 2 - 3, title, "t", "middle"))
            body.append(text(mid, y + h / 2 + 14, sub, "s", "middle"))
        else:
            body.append(text(mid, y + h / 2 + 5, title, "t", "middle"))
        css.append(opacity_keyframes(f"k{key}", spans[key]))
        css.append(f"#hl{key}{{animation:k{key} {T}s linear infinite both}}")

    # Flag on the finish box.
    fy = STEPS["G"][0] + 10
    fx = BOX_X + BOX_W - 34
    body.append(
        f'<g id="flag"><line x1="{fx}" y1="{fy}" x2="{fx}" y2="{fy + 28}" class="pole"/>'
        f'<path d="M{fx} {fy + 1} l16 6 -16 6z" class="flagcloth"/></g>'
    )
    css.append(opacity_keyframes("kflag", [(WIN["G"][0][0], T)], on=1.0))
    css.append(f"#flag{{opacity:0;animation:kflag {T}s linear infinite both}}")

    # The marker (Mario red), drawn last on the left side.
    css.append(pip_keyframes())
    css.append(f"#pip{{animation:pip {T}s linear infinite both}}")

    # ---------------------------------------------------------- notes panel
    panel_bottom = max(tops[s] + heights[s] for s in tops) + 14
    body.append(f'<rect x="{PANEL_X}" y="64" width="{PANEL_W}" height="{panel_bottom - 64}" rx="10" class="panel"/>')
    body.append(text(PANEL_X + 16, 88, "In-game notes", "t"))
    body.append(text(PANEL_X + 16, 106, "Six slots, one game. Quoted from Run 6.", "s"))

    # The label of the change being made, in the panel header.
    for i, (change, at) in enumerate(zip(NOTE_CHANGES, D_TIMES)):
        nxt = D_TIMES[i + 1] if i + 1 < len(D_TIMES) else WIPE_AT
        body.append(text(PANEL_X + PANEL_W - 16, 88, change["label"], "s accent", "end",
                         f' id="lab{i}"'))
        css.append(opacity_keyframes(f"klab{i}", [(at - 0.1, nxt)]))
        css.append(f"#lab{i}{{opacity:0;animation:klab{i} {T}s linear infinite both}}")
    body.append(text(PANEL_X + PANEL_W - 16, 88, "notes wiped", "s flagtext", "end", ' id="labwipe"'))
    css.append(opacity_keyframes("klabwipe", [(WIPE_AT, T)]))
    css.append(f"#labwipe{{opacity:0;animation:klabwipe {T}s linear infinite both}}")

    # When does each slot hold which text?
    holds: dict[int, list[tuple[int, float, float]]] = {}
    for i, (change, at) in enumerate(zip(NOTE_CHANGES, D_TIMES)):
        later = [D_TIMES[j] for j, c in enumerate(NOTE_CHANGES) if j > i and c["slot"] == change["slot"]]
        holds.setdefault(change["slot"], []).append((i, at, later[0] if later else WIPE_AT))
    final = {}   # what a still frame (reduced motion) shows: last text per slot
    for slot, items in holds.items():
        final[slot] = items[-1][0]

    for slot in range(1, 7):
        y, h = tops[slot], heights[slot]
        body.append(f'<rect x="{SLOT_X}" y="{y}" width="{SLOT_W}" height="{h}" rx="6" class="slot"/>')
        filled = [(a, b) for _, a, b in holds.get(slot, [])]
        empty_id = f"e{slot}"
        if filled:
            gaps, t0 = [], 0.0
            for a, b in sorted(filled):
                gaps.append((t0, a))
                t0 = b
            gaps.append((t0, T + 0.2))
            css.append(opacity_keyframes(f"k{empty_id}", gaps, fade=0.1))
            css.append(f"#{empty_id}{{opacity:0;animation:k{empty_id} {T}s linear infinite both}}")
            # A note-coloured fill while the slot is in use, flashing on change.
            body.append(f'<rect x="{SLOT_X}" y="{y}" width="{SLOT_W}" height="{h}" rx="6" class="note" id="n{slot}"/>')
            css.append(opacity_keyframes(f"kn{slot}", [(a, b) for a, b in filled]))
            css.append(f"#n{slot}{{opacity:1;animation:kn{slot} {T}s linear infinite both}}")
            body.append(f'<rect x="{SLOT_X}" y="{y}" width="{SLOT_W}" height="{h}" rx="6" class="flash" id="f{slot}"/>')
            css.append(opacity_keyframes(f"kf{slot}", [(a - 0.05, a + 0.45) for a, _ in filled], fade=0.2))
            css.append(f"#f{slot}{{opacity:0;animation:kf{slot} {T}s linear infinite both}}")
        # Words go on top of the fills: slot number, then "(empty)" whenever
        # the slot holds nothing.
        body.append(text(SLOT_X + 14, y + 18, str(slot), "num", "middle"))
        body.append(text(TEXT_X, y + 18, "(empty)", "s", "start", f' id="{empty_id}"'))
        for i, a, b in holds.get(slot, []):
            lines = textwrap.wrap(NOTE_CHANGES[i]["text"], WRAP)
            tid = f"t{i}"
            tspans = "".join(
                f'<tspan x="{TEXT_X}" y="{y + 18 + k * LINE_H}">{escape(line)}</tspan>'
                for k, line in enumerate(lines)
            )
            body.append(f'<text class="q" id="{tid}">{tspans}</text>')
            still = 1 if final[slot] == i else 0
            css.append(opacity_keyframes(f"k{tid}", [(a, b)], fade=0.2))
            css.append(f"#{tid}{{opacity:{still};animation:k{tid} {T}s linear infinite both}}")

    foot = panel_bottom + 26
    body.append(text(PANEL_X + 4, foot,
                     f"Run 6 changed its notes {TOTAL_CHANGES_IN_RUN} times; three changes are shown.", "s"))
    body.append(text(PANEL_X + 4, foot + 20,
                     "GAME_NOTES=0 runs the same loop without this panel.", "s mono"))
    body.append(text(PANEL_X + 4, foot + 40,
                     "Nothing here is carried into the next game.", "s"))

    pip = f'<g id="pip"><circle r="9" class="pipdot"/><circle r="3.2" class="pipeye"/></g>'

    style = f"""
:root{{--bg:#ffffff;--bd:#d0d7de;--fg:#1f2328;--mu:#59636e;--box:#f6f8fa;--ac:#0969da;
--acf:rgba(9,105,218,.12);--nf:#fff8c5;--ns:#d4a72c;--gr:#1a7f37;--grf:rgba(26,127,55,.14);--red:#e52521}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0d1117;--bd:#30363d;--fg:#e6edf3;--mu:#9198a1;
--box:#161b22;--ac:#4493f8;--acf:rgba(68,147,248,.18);--nf:rgba(187,128,9,.16);--ns:#bb8009;
--gr:#3fb950;--grf:rgba(63,185,80,.16);--red:#ff5a52}}}}
text{{font-family:{FONT};fill:var(--fg)}}
.card{{fill:var(--bg);stroke:var(--bd)}}
.h{{font-size:16px;font-weight:600}}
.t{{font-size:13.5px;font-weight:600}}
.s{{font-size:11.5px;fill:var(--mu)}}
.q{{font-size:11.5px;fill:var(--fg)}}
.lab{{font-size:11px;fill:var(--mu);font-weight:600}}
.num{{font-size:12px;font-weight:700;fill:var(--mu)}}
.mono{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
.accent{{fill:var(--ac);font-weight:600}}
.flagtext{{fill:var(--gr);font-weight:600}}
.step{{fill:var(--box);stroke:var(--bd);stroke-width:1.2}}
.hl{{fill:var(--acf);stroke:var(--ac);stroke-width:2;opacity:0}}
.hl.flag{{fill:var(--grf);stroke:var(--gr)}}
.edge{{stroke:var(--mu);stroke-width:1.4}}
.panel{{fill:var(--bg);stroke:var(--bd);stroke-dasharray:4 3}}
.slot{{fill:var(--box);stroke:var(--bd)}}
.note{{fill:var(--nf);stroke:var(--ns)}}
.flash{{fill:none;stroke:var(--ac);stroke-width:2.5}}
.pole{{stroke:var(--mu);stroke-width:2}}
.flagcloth{{fill:var(--gr)}}
.pipdot{{fill:var(--red);stroke:var(--bg);stroke-width:2.5}}
.pipeye{{fill:#fff}}
#pip{{transform:translate({PIP_X}px,{cy("A")}px)}}
{chr(10).join(c for c in css if c)}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}#pip{{opacity:0}}}}
"""
    defs = ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            'markerHeight="7" orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" '
            'style="fill:var(--mu)"/></marker></defs>')
    title = ("One V3 game: the harness loop and the six in-game notes. A marker goes round the "
             "loop three times; each time Astra changes one note (quoted from Run 6). At the flag "
             "the result is saved and the notes are wiped.")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-labelledby="ttl">\n<title id="ttl">{escape(title)}</title>\n'
        f"<style>{style}</style>\n{defs}\n"
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="12" class="card"/>\n'
        + text(BOX_X, 40, "One V3 game", "h") + "\n"
        + text(PANEL_X, 40, "What Astra keeps while it plays", "h") + "\n"
        + "\n".join(body) + "\n" + pip + "\n</svg>\n"
    )


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes, loop {T}s)")

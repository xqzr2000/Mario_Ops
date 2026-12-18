#!/usr/bin/env python3
"""Bundle finished runs into a round and push it as a branch for review.

Run from Mario_OpenAI in the Codespace, after the games of one round:

    python tools/bundle_runs.py --round astra-notes-v1 --runs 7-12
    python tools/bundle_runs.py --round astra-notes-v1 --runs 7-12 --no-push   # look first

It copies each runs/run_NNNN/ folder (summary.json, trace.jsonl, run.mp4,
frames/) to experiments/<round>/, writes round.json (every run, plus totals
per provider / model / notes on-off) and results.md (the same as tables),
commits that on a new branch runs/<round> made from origin/main, and pushes
it. Merge the branch like a PR. Your own checkout is never switched or
changed: the commit happens in a temporary git worktree.

Nothing here calls a model API, and nothing reads earlier rounds back into
a game: experiments/ is evidence for people (and Claude) to read.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # Mario_OpenAI/
MAX_FILE_BYTES = 5 * 1024 * 1024
ROUND_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,60}$")
COPY = ("summary.json", "trace.jsonl", "run.mp4", "frames")


def git(*args: str, cwd: Path | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd or HERE, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"git {' '.join(args)} failed:\n{out.stderr.strip()}")
    return out.stdout.strip()


def parse_runs(spec: str) -> list[int]:
    """'7-12', '7,9,11' or 'run_0007,run_0008' -> sorted run numbers."""
    numbers: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        part = part.removeprefix("run_")
        if "-" in part:
            lo, hi = (int(x.removeprefix("run_")) for x in part.split("-", 1))
            if lo > hi:
                raise ValueError(f"bad range {part}")
            numbers.update(range(lo, hi + 1))
        else:
            numbers.add(int(part))
    if not numbers:
        raise ValueError("no runs given")
    return sorted(numbers)


def run_record(run_id: str, summary: dict) -> dict:
    return {
        "run": run_id,
        "provider": summary.get("provider", "openai"),
        "model": summary.get("model"),
        "harness_version": summary.get("harness_version"),
        # V2 has no in-game notes at all (None, not "off"). V3 runs from
        # before the switch existed always had them on.
        "game_notes": (
            summary.get("game_notes", True) if summary.get("harness_version") == 3 else None
        ),
        "reasoning_effort": summary.get("reasoning_effort"),
        "flag_get": bool(summary.get("flag_get")),
        "final_x": summary.get("final_x_position"),
        "max_x": summary.get("max_x_position"),
        "game_seconds": summary.get("game_seconds"),
        "stop_reason": summary.get("stop_reason"),
        "decisions": summary.get("decisions"),
        "api_calls": summary.get("api_calls"),
        "api_seconds": summary.get("api_seconds"),
        "reasoning_tokens": summary.get("reasoning_tokens"),
        "format_retries": summary.get("format_retries", 0),
        "note_updates": summary.get("note_updates", summary.get("memory_updates", 0)),
        "estimated_cost_usd": summary.get("estimated_cost_usd"),
        "created_at": summary.get("created_at"),
    }


def per_call(rows: list[dict], field: str, digits: int):
    calls = sum(r["api_calls"] or 0 for r in rows)
    if not calls or any(r[field] is None for r in rows):
        return None
    return round(sum(r[field] for r in rows) / calls, digits)


def group_totals(runs: list[dict]) -> list[dict]:
    """One row per condition. Games that ended on an API error are not
    results of the model, so they are counted separately, not as losses."""
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        key = (r["provider"], r["model"], r["harness_version"], r["game_notes"],
               r["reasoning_effort"])
        groups.setdefault(key, []).append(r)
    totals = []
    for (provider, model, version, notes, effort), all_rows in groups.items():
        rows = [r for r in all_rows if r["stop_reason"] != "api error"]
        if not rows:
            continue
        xs = [r["final_x"] or 0 for r in rows]
        costs = [r["estimated_cost_usd"] or 0.0 for r in rows]
        flags = sum(r["flag_get"] for r in rows)
        totals.append(
            {
                "provider": provider,
                "model": model,
                "harness_version": version,
                "game_notes": notes,
                "reasoning_effort": effort,
                "runs": len(rows),
                "api_error_games": len(all_rows) - len(rows),
                "flags": flags,
                "flag_rate": flags / len(rows),
                "mean_final_x": round(statistics.mean(xs), 1),
                "best_final_x": max(xs),
                "mean_game_seconds": round(statistics.mean(r["game_seconds"] or 0 for r in rows), 3),
                "seconds_per_call": per_call(rows, "api_seconds", 1),
                "reasoning_tokens_per_call": per_call(rows, "reasoning_tokens", 0),
                "estimated_cost_usd_total": round(sum(costs), 4),
                "run_ids": [r["run"] for r in rows],
            }
        )
    return sorted(
        totals,
        key=lambda t: (t["provider"], t["model"] or "", -(t["harness_version"] or 0),
                       t["game_notes"] is not True),
    )


def dash(value) -> str:
    return "—" if value is None else f"{value:,}"


def harness_label(version, notes) -> str:
    if version != 3:
        return f"V{version} (no notes)"
    return "V3 + in-game notes" if notes else "V3, notes off"


def results_markdown(round_name: str, manifest: dict) -> str:
    lines = [
        f"# Round `{round_name}`",
        "",
        f"Bundled {manifest['bundled_at'][:16].replace('T', ' ')} from harness commit "
        f"`{manifest['harness_commit'][:7]}`. One game per run; in-game notes, where "
        "on, start empty every game. Costs are the harness's estimates.",
        "",
        "## By condition",
        "",
        "| Provider | Model | Effort | Harness | Runs | Flags | Mean final x | Best final x "
        "| s / call | Reasoning tok / call | Est. cost |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in manifest["conditions"]:
        lines.append(
            f"| {t['provider']} | `{t['model']}` | {t['reasoning_effort'] or '—'} | "
            f"{harness_label(t['harness_version'], t['game_notes'])} | {t['runs']} | "
            f"{t['flags']} | {t['mean_final_x']:,} | {t['best_final_x']:,} | "
            f"{dash(t['seconds_per_call'])} | {dash(t['reasoning_tokens_per_call'])} | "
            f"${t['estimated_cost_usd_total']:.2f} |"
        )
    errors = sum(r["stop_reason"] == "api error" for r in manifest["runs"])
    if errors:
        lines += ["", f"{errors} game(s) ended on an API error and are left out of these totals."]
    lines += [
        "",
        "## Runs",
        "",
        "| Run | Model | Harness | Result | Final x | Game time | Note changes | Calls | Est. cost |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in manifest["runs"]:
        result = "FLAG" if r["flag_get"] else (r["stop_reason"] or "")
        lines.append(
            f"| [{r['run']}]({r['run']}/) | `{r['model']}` | {harness_label(r['harness_version'], r['game_notes'])} | {result} | "
            f"{(r['final_x'] or 0):,} | {r['game_seconds'] or 0:.3f} s | {r['note_updates']} | "
            f"{r['api_calls']} | ${(r['estimated_cost_usd'] or 0):.4f} |"
        )
    return "\n".join(lines) + "\n"


def compare_url(round_branch: str) -> str | None:
    url = git("remote", "get-url", "origin")
    m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", url)
    if not m:
        return None
    return f"https://github.com/{m.group(1)}/{m.group(2)}/compare/main...{round_branch}?expand=1"


def build_round(round_name: str, run_numbers: list[int], runs_dir: Path,
                benchmarks: list[Path], dest: Path) -> dict:
    """Copy runs and write round.json + results.md into dest. Returns the manifest."""
    records = []
    for n in run_numbers:
        run_id = f"run_{n:04d}"
        src = runs_dir / run_id
        summary_path = src / "summary.json"
        if not summary_path.is_file():
            raise SystemExit(f"{summary_path} not found -- is --runs right?")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        out = dest / run_id
        out.mkdir(parents=True)
        for name in COPY:
            item = src / name
            if item.is_dir():
                shutil.copytree(item, out / name)
            elif item.is_file():
                shutil.copy2(item, out / name)
        records.append(run_record(run_id, summary))

    for bench in benchmarks:
        shutil.copy2(bench, dest / bench.name)

    too_big = [p for p in dest.rglob("*") if p.is_file() and p.stat().st_size > MAX_FILE_BYTES]
    if too_big:
        raise SystemExit(f"refusing files over 5 MB: {[str(p) for p in too_big]}")

    manifest = {
        "round": round_name,
        "bundled_at": datetime.now().isoformat(timespec="seconds"),
        "harness_commit": git("rev-parse", "HEAD"),
        "runs_dir": str(runs_dir),
        "benchmarks": [b.name for b in benchmarks],
        "conditions": group_totals(records),
        "runs": records,
    }
    (dest / "round.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (dest / "results.md").write_text(results_markdown(round_name, manifest), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--round", required=True, help="short name, e.g. astra-notes-v1")
    parser.add_argument("--runs", required=True, help="e.g. 7-12 or 7,9,11")
    parser.add_argument("--runs-dir", default="runs", help="where openai_play.py wrote runs")
    parser.add_argument("--benchmark", action="append", default=[], type=Path,
                        help="benchmark_*.json to include (repeatable)")
    parser.add_argument("--no-push", action="store_true",
                        help="build the round in a temp folder and print it; no git changes")
    args = parser.parse_args()

    if not ROUND_RE.match(args.round):
        parser.error("--round: lowercase letters, digits, '.', '_' or '-' (2-61 chars)")
    try:
        run_numbers = parse_runs(args.runs)
    except ValueError as exc:
        parser.error(f"--runs: {exc}")
    runs_dir = (HERE / args.runs_dir) if not Path(args.runs_dir).is_absolute() else Path(args.runs_dir)
    for bench in args.benchmark:
        if not bench.is_file():
            parser.error(f"--benchmark: {bench} not found")
    missing = [n for n in run_numbers if not (runs_dir / f"run_{n:04d}" / "summary.json").is_file()]
    if missing:
        parser.error(f"--runs: no summary.json for {missing} in {runs_dir}")

    branch = f"runs/{args.round}"
    rel_dest = Path("Mario_OpenAI") / "experiments" / args.round

    if args.no_push:
        tmp = Path(tempfile.mkdtemp(prefix="bundle-"))
        manifest = build_round(args.round, run_numbers, runs_dir, args.benchmark, tmp / args.round)
        print((tmp / args.round / "results.md").read_text())
        print(f"Dry run: built in {tmp / args.round}. Nothing committed or pushed.")
        return

    git("fetch", "origin", "main")
    if git("ls-remote", "--heads", "origin", branch):
        raise SystemExit(f"branch {branch} already exists on GitHub -- pick another --round name")
    repo_root = Path(git("rev-parse", "--show-toplevel"))
    if (repo_root / rel_dest).exists():
        raise SystemExit(f"{rel_dest} already exists -- pick another --round name")

    if git("branch", "--list", branch):
        raise SystemExit(f"a local branch {branch} already exists -- delete it or pick another --round")
    worktree = Path(tempfile.mkdtemp(prefix="bundle-wt-"))
    git("worktree", "add", "-b", branch, str(worktree), "origin/main")
    pushed = False
    try:
        manifest = build_round(args.round, run_numbers, runs_dir, args.benchmark,
                               worktree / rel_dest)
        git("add", "--", str(rel_dest), cwd=worktree)
        staged = git("diff", "--cached", "--name-only", cwd=worktree).splitlines()
        expected = [p for p in (worktree / rel_dest).rglob("*") if p.is_file()]
        if len(staged) != len(expected):
            raise SystemExit(
                f"only {len(staged)} of {len(expected)} files would be committed "
                "(check .gitignore); nothing pushed"
            )
        n = len(manifest["runs"])
        git("commit", "-q", "-m",
            f"Add run round {args.round} ({n} game{'s' * (n != 1)})", cwd=worktree)
        git("push", "-q", "-u", "origin", branch, cwd=worktree)
        pushed = True
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=HERE)
        if not pushed:
            # Nothing reached GitHub: leave no half-made branch behind.
            subprocess.run(["git", "branch", "-D", branch], cwd=HERE, capture_output=True)

    print(results_markdown(args.round, manifest))
    n = len(manifest["runs"])
    print(f"Pushed {branch} with {n} run{'s' * (n != 1)}.")
    url = compare_url(branch)
    if url:
        print(f"Open the pull request: {url}")


if __name__ == "__main__":
    sys.exit(main())

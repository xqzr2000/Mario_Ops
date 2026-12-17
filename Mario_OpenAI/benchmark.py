"""Run the Mario_OpenAI harness repeatedly and aggregate noisy outcomes.

Examples:
    python benchmark.py --compare --runs 5 --baseline-model gpt-6-astra
    HARNESS_VERSION=3 GAME_NOTES=0 python benchmark.py --runs 3
    MODEL_PROVIDER=deepseek HARNESS_VERSION=3 python benchmark.py --runs 3

Provider, notes on/off and the other settings come from the environment,
exactly as for openai_play.py, and are recorded in the report.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import config

SUMMARY_RE = re.compile(r"Summary saved to:\s*(.+summary\.json)")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def run_once(env: dict[str, str]) -> dict:
    summary_path = None
    with subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).with_name("openai_play.py"))],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            match = SUMMARY_RE.match(line)
            if match:
                summary_path = Path(match.group(1).strip())
        if proc.wait():
            raise RuntimeError(f"openai_play.py exited with status {proc.returncode}")
    if not summary_path:
        raise RuntimeError("could not find summary.json path in openai_play.py output")

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["summary_path"] = str(summary_path)
    return data


class Profile(NamedTuple):
    label: str
    model: str
    effort: str
    frames: int
    turns: int


def comparison_profiles(model: str, baseline: str | None) -> list[Profile]:
    profiles = [
        Profile("low-3", model, "low", 3, 0),
        Profile("high-3", model, "high", 3, 0),
        Profile("high-5", model, "high", 5, 0),
        Profile("high-5-memory", model, "high", 5, 3),
    ]
    if baseline:
        profiles.insert(0, Profile("baseline", baseline, "low", 3, 0))
    return profiles


def aggregate_runs(rows: list[dict], profile: Profile, runs: int, budget: int) -> dict:
    xs = [float(r["final_x_position"]) for r in rows]
    calls = [float(r["api_calls"]) for r in rows]
    costs = [float(r.get("estimated_cost_usd", 0.0)) for r in rows]
    px_per_call = [x / c if c else 0.0 for x, c in zip(xs, calls)]
    flags = sum(bool(r["flag_get"]) for r in rows)

    return {
        "created_at": datetime.now().isoformat(),
        "requested_runs": runs,
        "successful_runs": len(rows),
        "provider": config.PROVIDER,
        "model": profile.model,
        "game_notes": config.GAME_NOTES if config.HARNESS_VERSION == 3 else None,
        "max_decisions": budget,
        "reasoning_effort": profile.effort,
        "stateful_turns": profile.turns,
        "profile": profile.label,
        "harness_version": config.HARNESS_VERSION,
        "temporal_frames": profile.frames,
        "best_x": max(r["max_x_position"] for r in rows),
        "median_peak_x": statistics.median(r["max_x_position"] for r in rows),
        "median_game_seconds": statistics.median(r["game_seconds"] for r in rows),
        "past_20s_rate": sum(r["nes_frames"] > 20 * 60 for r in rows) / len(rows),
        "completion_rate": flags / len(rows),
        "final_x": {
            "min": min(xs),
            "p25": percentile(xs, 0.25),
            "median": statistics.median(xs),
            "p75": percentile(xs, 0.75),
            "max": max(xs),
            "mean": statistics.mean(xs),
        },
        "api_calls_mean": statistics.mean(calls),
        "px_per_api_call_mean": statistics.mean(px_per_call),
        "estimated_cost_usd_total": sum(costs),
        "estimated_cost_usd_mean": statistics.mean(costs),
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5, help="attempts per profile")
    parser.add_argument("--model", default=config.MODEL)
    parser.add_argument("--max-decisions", type=int, default=config.MAX_DECISIONS)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--stateful-turns", type=int)
    parser.add_argument("--compare", action="store_true", help="run four fixed profiles")
    parser.add_argument("--baseline-model", help="add a reference model to --compare")
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.runs < 1 or args.max_decisions < 1:
        parser.error("runs and max-decisions must be positive")
    if config.HARNESS_VERSION == 3 and (args.compare or args.stateful_turns):
        parser.error("v3 uses per-life memory. --compare and response chains require v2.")
    if args.compare:
        if args.reasoning_effort is not None or args.stateful_turns is not None:
            parser.error("--compare fixes reasoning effort and stateful turns")
        profiles = comparison_profiles(args.model, args.baseline_model)
    else:
        if args.baseline_model:
            parser.error("--baseline-model requires --compare")
        profiles = [
            Profile(
                "single",
                args.model,
                config.REASONING_EFFORT
                if args.reasoning_effort is None
                else args.reasoning_effort,
                config.TEMPORAL_FRAMES,
                config.STATEFUL_TURNS if args.stateful_turns is None else args.stateful_turns,
            )
        ]
    if not os.environ.get(config.API_KEY_ENV):
        parser.error(f"set {config.API_KEY_ENV} before benchmarking")

    output = (
        Path(args.output)
        if args.output
        else Path(f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    )
    results = []
    failed = False
    for profile in profiles:
        env = dict(
            os.environ,
            # New and legacy names, so either spelling in the caller's
            # environment is overridden by the profile.
            MODEL=profile.model,
            OPENAI_MODEL=profile.model,
            STOP_ON_DEATH="1",
            MAX_DECISIONS=str(args.max_decisions),
            REASONING_EFFORT=profile.effort,
            OPENAI_REASONING_EFFORT=profile.effort,
            TEMPORAL_FRAMES=str(profile.frames),
            STATEFUL_TURNS=str(profile.turns),
        )
        rows = []
        for i in range(1, args.runs + 1):
            print(f"\n=== {profile.label} / {profile.model} / {i} of {args.runs} ===")
            try:
                rows.append(run_once(env))
            except RuntimeError as exc:
                failed = True
                print(
                    f"[benchmark] {exc}, skipping remaining attempts for this profile",
                    file=sys.stderr,
                )
                break

        if rows:
            result = aggregate_runs(rows, profile, args.runs, args.max_decisions)
            results.append(result)
            print(
                f"{profile.label}: peak x median {result['median_peak_x']:.0f}, "
                f"best {result['best_x']}, median {result['median_game_seconds']:.2f}s, "
                f"past 20s {result['past_20s_rate']:.0%}, "
                f"flags {result['completion_rate']:.0%}, "
                f"mean cost ${result['estimated_cost_usd_mean']:.4f}"
            )
        elif args.compare:
            results.append(
                {
                    "profile": profile.label,
                    "harness_version": config.HARNESS_VERSION,
                    "model": profile.model,
                    "requested_runs": args.runs,
                    "successful_runs": 0,
                }
            )
        if results:
            report = {"profiles": results} if args.compare else results[0]
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"saved: {output}")
    if failed:
        raise SystemExit("benchmark incomplete, check failed runs above")


if __name__ == "__main__":
    main()

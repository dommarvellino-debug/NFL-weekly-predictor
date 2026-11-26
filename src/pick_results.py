"""Grade published weekly picks against completed games.

The prediction export is a snapshot of what the model said *before* kickoff.
This module never changes those probabilities; it joins them to final scores
from nflverse and writes ``web/data/pick-results.json`` so the UI can show a
real, auditable record of published picks. Unplayed games stay pending.

Run:  python -m src.pick_results
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import data as nfl_data

WEB_DATA = Path(__file__).resolve().parents[1] / "web" / "data"
PREDICTIONS_PATH = WEB_DATA / "predictions.json"
RESULTS_PATH = WEB_DATA / "pick-results.json"
CONFIDENCE_LEVELS = ("high", "moderate", "low")


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def grade(predictions: dict, schedule: pd.DataFrame) -> dict:
    """Return a JSON-ready grading report for one published prediction slate."""
    by_id = schedule.set_index("game_id", drop=False)
    graded: list[dict] = []

    for game in predictions["games"]:
        game_id = game["game_id"]
        if game_id not in by_id.index:
            continue  # schedule row not published yet
        row = by_id.loc[game_id]
        home_score, away_score = row["home_score"], row["away_score"]
        if pd.isna(home_score) or pd.isna(away_score):
            continue  # still pending

        home = game["home"]["abbr"]
        away = game["away"]["abbr"]
        if home_score > away_score:
            actual_winner = home
        elif away_score > home_score:
            actual_winner = away
        else:
            actual_winner = None  # tie: no winning pick to credit

        pick = game["predicted_winner"]
        confidence = game["confidence"]
        win_prob = (
            game["home"]["win_prob"] if pick == home else game["away"]["win_prob"]
        )
        graded.append({
            "game_id": game_id,
            "gameday": game["gameday"],
            "matchup": f"{away} @ {home}",
            "predicted_winner": pick,
            "actual_winner": actual_winner,
            "home_score": int(home_score),
            "away_score": int(away_score),
            "win_prob": win_prob,
            "confidence": confidence,
            "correct": actual_winner is not None and pick == actual_winner,
        })

    correct = sum(game["correct"] for game in graded)
    by_confidence = {}
    for level in CONFIDENCE_LEVELS:
        subset = [game for game in graded if game["confidence"] == level]
        if subset:
            hits = sum(game["correct"] for game in subset)
            by_confidence[level] = {
                "graded": len(subset),
                "correct": hits,
                "accuracy": round(hits / len(subset), 4),
            }

    return {
        "season": predictions["season"],
        "week": predictions["week"],
        "generated_at": _utc_now(),
        "summary": {
            "graded": len(graded),
            "correct": correct,
            "accuracy": round(correct / len(graded), 4) if graded else None,
            "pending": len(predictions["games"]) - len(graded),
        },
        "by_confidence": by_confidence,
        "games": graded,
    }


def build_results(predictions_path: Path = PREDICTIONS_PATH) -> dict:
    """Load the published slate and grade it against current nflverse scores."""
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    schedule = nfl_data.load_schedules(predictions["season"])
    return grade(predictions, schedule)


def write_results(report: dict, path: Path = RESULTS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def main() -> None:
    report = build_results()
    path = write_results(report)
    summary = report["summary"]
    print(
        f"{report['season']} Week {report['week']} pick tracker: "
        f"{summary['correct']}/{summary['graded']} correct "
        f"({summary['accuracy']:.1%}) • {summary['pending']} pending"
        if summary["accuracy"] is not None
        else f"{report['season']} Week {report['week']}: no graded picks yet"
    )
    for game in report["games"]:
        mark = "W" if game["correct"] else "L"
        print(
            f"  {mark}  {game['matchup']:<18} {game['predicted_winner']:<4} "
            f"{game['away_score']}-{game['home_score']}"
        )
    print(f"Saved pick results -> {path}")


if __name__ == "__main__":
    main()

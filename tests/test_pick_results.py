"""Offline tests for grading published picks against final scores."""

import pandas as pd

from src import pick_results


def _predictions() -> dict:
    def game(game_id, gameday, away, home, pick, prob, confidence):
        return {
            "game_id": game_id,
            "gameday": gameday,
            "away": {"abbr": away, "win_prob": round(1 - prob, 4)},
            "home": {"abbr": home, "win_prob": prob},
            "predicted_winner": pick,
            "confidence": confidence,
        }

    return {
        "season": 2026,
        "week": 12,
        "games": [
            game("2026_12_GB_LA", "2026-11-25", "GB", "LA", "LA", 0.63, "moderate"),
            game("2026_12_PHI_DAL", "2026-11-26", "PHI", "DAL", "DAL", 0.685, "moderate"),
            game("2026_12_NYJ_MIA", "2026-11-26", "NYJ", "MIA", "MIA", 0.663, "moderate"),
            game("2026_12_CHI_DET", "2026-11-26", "CHI", "DET", "DET", 0.653, "moderate"),
        ],
    }


def _schedule() -> pd.DataFrame:
    return pd.DataFrame({
        "game_id": [
            "2026_12_GB_LA", "2026_12_PHI_DAL",
            "2026_12_NYJ_MIA", "2026_12_CHI_DET",
        ],
        "home_score": [26.0, 17.0, 21.0, None],
        "away_score": [13.0, 20.0, 21.0, None],
    })


def test_grade_counts_wins_losses_ties_and_pending():
    report = pick_results.grade(_predictions(), _schedule())

    assert report["season"] == 2026
    assert report["week"] == 12
    assert report["summary"]["graded"] == 3
    assert report["summary"]["correct"] == 1
    assert report["summary"]["accuracy"] == round(1 / 3, 4)
    assert report["summary"]["pending"] == 1

    rows = {game["game_id"]: game for game in report["games"]}
    assert rows["2026_12_GB_LA"]["correct"] is True
    assert rows["2026_12_GB_LA"]["actual_winner"] == "LA"
    assert rows["2026_12_PHI_DAL"]["correct"] is False
    assert rows["2026_12_PHI_DAL"]["actual_winner"] == "PHI"
    assert rows["2026_12_NYJ_MIA"]["correct"] is False
    assert rows["2026_12_NYJ_MIA"]["actual_winner"] is None
    assert "2026_12_CHI_DET" not in rows


def test_grade_reports_confidence_breakdown_and_timestamp():
    report = pick_results.grade(_predictions(), _schedule())

    assert report["by_confidence"]["moderate"] == {
        "graded": 3, "correct": 1, "accuracy": round(1 / 3, 4)
    }
    assert report["generated_at"].endswith("Z")
    assert report["games"][0]["win_prob"] == 0.63


def test_grade_handles_empty_slate():
    predictions = {"season": 2026, "week": 12, "games": []}
    report = pick_results.grade(predictions, _schedule())
    assert report["summary"]["graded"] == 0
    assert report["summary"]["accuracy"] is None
    assert report["games"] == []

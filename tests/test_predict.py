"""Leakage guard for published weekly slates."""

import pandas as pd
import pytest

from src import predict


def test_generate_refuses_to_revise_a_started_week(monkeypatch):
    schedule = pd.DataFrame({
        "season": [2026, 2026],
        "week": [12, 12],
        "game_id": ["2026_12_GB_LA", "2026_12_CHI_DET"],
        "home_score": [26.0, None],
        "away_score": [13.0, None],
    })
    monkeypatch.setattr(predict.nfl_data, "load_schedules", lambda season: schedule)

    with pytest.raises(ValueError, match="already has 1 completed games"):
        predict.generate_week_predictions(week=12, season=2026, artifact={})


def test_upcoming_week_is_first_with_unplayed_games():
    schedule = pd.DataFrame({
        "week": [11, 11, 12, 12],
        "home_score": [20.0, 17.0, None, None],
    })
    assert predict.upcoming_week(schedule) == 12

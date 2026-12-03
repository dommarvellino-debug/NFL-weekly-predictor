"""Offline tests for the always-on FastAPI server."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import live


@pytest.fixture(autouse=True)
def restore_state():
    original = dict(live.state)
    yield
    live.state.clear()
    live.state.update(original)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_api_endpoints_serve_current_json_with_no_store(tmp_path, monkeypatch):
    predictions = {
        "season": 2026,
        "week": 12,
        "generated_at": "2026-11-25T16:35:30Z",
        "games": [],
    }
    metrics = {"recent_average": {"accuracy": 0.66}}
    results = {"summary": {"graded": 1, "correct": 1, "pending": 15}}
    live_scores_payload = {
        "source": "ESPN public scoreboard",
        "season": 2026,
        "week": 12,
        "generated_at": "2026-12-03T08:40:00Z",
        "games": [],
    }

    for attr, name, payload in (
        ("PREDICTIONS_PATH", "predictions.json", predictions),
        ("METRICS_PATH", "model-metrics.json", metrics),
        ("RESULTS_PATH", "pick-results.json", results),
        ("LIVE_SCORES_PATH", "live-scores.json", live_scores_payload),
    ):
        monkeypatch.setattr(live, attr, tmp_path / name)
        _write_json(tmp_path / name, payload)

    client = TestClient(live.app)  # no lifespan: no background network calls
    for path, payload in (
        ("/api/predictions", predictions),
        ("/api/metrics", metrics),
        ("/api/results", results),
        ("/api/live-scores", live_scores_payload),
    ):
        response = client.get(path)
        assert response.status_code == 200
        assert response.json() == payload
        assert response.headers["cache-control"] == "no-store"

    status = client.get("/api/status")
    assert status.status_code == 200
    assert status.headers["cache-control"] == "no-store"
    body = status.json()
    assert body["last_prediction"]["week"] == 12
    assert body["last_results_summary"]["pending"] == 15
    assert body["live_scores_interval_seconds"] >= 15

    home = client.get("/")
    assert home.status_code == 200
    assert "Weekly Board" in home.text
    assert "live-scoreboard" in home.text


def test_api_returns_404_when_export_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PREDICTIONS_PATH", tmp_path / "missing.json")

    response = TestClient(live.app).get("/api/predictions")

    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"


def test_refresh_results_writes_report_and_updates_state(tmp_path, monkeypatch):
    report = {
        "season": 2026,
        "week": 12,
        "generated_at": "2026-12-03T12:00:00Z",
        "summary": {"graded": 3, "correct": 2, "accuracy": 0.6667, "pending": 13},
        "by_confidence": {},
        "games": [],
    }
    out = tmp_path / "pick-results.json"
    monkeypatch.setattr(live.pick_results, "build_results", lambda: report)
    monkeypatch.setattr(live, "RESULTS_PATH", out)

    assert live.refresh_results() is report

    assert json.loads(out.read_text(encoding="utf-8")) == report
    assert live.state["last_results_summary"] == report["summary"]
    assert live.state["last_results_refresh"].endswith("Z")
    assert live.state["results_error"] is None


def test_refresh_live_scores_uses_published_week_and_updates_state(tmp_path, monkeypatch):
    predictions = tmp_path / "predictions.json"
    _write_json(predictions, {"season": 2026, "week": 13, "games": []})
    out = tmp_path / "live-scores.json"
    payload = {
        "source": "ESPN public scoreboard",
        "season": 2026,
        "week": 13,
        "generated_at": "2026-12-03T08:40:00Z",
        "games": [],
    }
    calls = {}

    def fake_refresh(season, week, path):
        calls.update(season=season, week=week, path=path)
        return payload

    monkeypatch.setattr(live, "PREDICTIONS_PATH", predictions)
    monkeypatch.setattr(live, "LIVE_SCORES_PATH", out)
    monkeypatch.setattr(live.live_scores, "refresh", fake_refresh)

    assert live.refresh_live_scores() is payload

    assert calls == {"season": 2026, "week": 13, "path": out}
    assert live.state["last_live_scores_week"] == 13
    assert live.state["last_live_scores_refresh"].endswith("Z")
    assert live.state["live_scores_error"] is None


def test_predictions_skip_a_week_that_already_started(tmp_path, monkeypatch):
    schedule = pd.DataFrame({
        "week": [12, 12],
        "home_score": [26.0, None],
    })
    published = {"season": 2026, "week": 12, "generated_at": "2026-11-25T16:35:30Z"}
    path = tmp_path / "predictions.json"
    _write_json(path, published)

    monkeypatch.setattr(live.nfl_data, "load_schedules", lambda season: schedule)
    monkeypatch.setattr(live, "PREDICTIONS_PATH", path)
    monkeypatch.setattr(
        live.predict,
        "generate_week_predictions",
        lambda **kwargs: pytest.fail("started week must not be regenerated"),
    )

    assert live.refresh_predictions_if_needed() is None
    assert live.state["last_prediction"]["week"] == 12
    assert live.state["predictions_error"] is None


def test_predictions_publish_next_fully_unplayed_week(tmp_path, monkeypatch):
    schedule = pd.DataFrame({
        "week": [12, 12, 13, 13],
        "home_score": [20.0, 17.0, None, None],
    })
    path = tmp_path / "predictions.json"
    _write_json(path, {"season": 2026, "week": 12})

    calls = {}

    def fake_generate(week, season, artifact):
        calls.update(week=week, season=season, artifact=artifact)
        return pd.DataFrame({"game_id": ["2026_13_TEST"]})

    payload = {
        "season": 2026,
        "week": 13,
        "generated_at": "2026-12-03T12:00:00Z",
        "games": [],
    }
    monkeypatch.setattr(live.nfl_data, "load_schedules", lambda season: schedule)
    monkeypatch.setattr(live, "PREDICTIONS_PATH", path)
    monkeypatch.setattr(live.predict, "load_model", lambda: {"C": 0.03})
    monkeypatch.setattr(live.predict, "generate_week_predictions", fake_generate)
    monkeypatch.setattr(live.predict, "to_json", lambda *args: payload)
    monkeypatch.setattr(live.predict, "write_model_metrics", lambda artifact: None)

    assert live.refresh_predictions_if_needed() == payload

    assert calls == {"week": 13, "season": 2026, "artifact": {"C": 0.03}}
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert live.state["last_prediction"]["week"] == 13
    assert live.state["last_predictions_generated"].endswith("Z")


def test_predictions_skip_a_partially_started_new_week(tmp_path, monkeypatch):
    schedule = pd.DataFrame({
        "week": [12, 13, 13],
        "home_score": [20.0, 26.0, None],
    })
    path = tmp_path / "predictions.json"
    _write_json(path, {"season": 2026, "week": 12})

    monkeypatch.setattr(live.nfl_data, "load_schedules", lambda season: schedule)
    monkeypatch.setattr(live, "PREDICTIONS_PATH", path)
    monkeypatch.setattr(
        live.predict,
        "generate_week_predictions",
        lambda **kwargs: pytest.fail("partly started week must not be regenerated"),
    )

    assert live.refresh_predictions_if_needed() is None
    assert live.state["last_prediction"]["week"] == 12

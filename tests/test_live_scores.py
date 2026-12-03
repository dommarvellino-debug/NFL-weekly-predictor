"""Offline tests for the ESPN live-score feed."""

from __future__ import annotations

import json

from src import live_scores


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _event(state="in", description="In Progress"):
    return {
        "id": "401873096",
        "date": "2026-12-04T01:15Z",
        "status": {
            "period": 2,
            "displayClock": "7:31",
            "type": {"state": state, "description": description, "detail": "Q2 7:31"},
        },
        "competitions": [{
            "competitors": [
                {
                    "homeAway": "away",
                    "score": "13",
                    "winner": state == "post",
                    "team": {"abbreviation": "KC", "displayName": "Kansas City Chiefs"},
                    "records": [{"summary": "7-5"}],
                },
                {
                    "homeAway": "home",
                    "score": "10",
                    "team": {"abbreviation": "LAR", "displayName": "Los Angeles Rams"},
                },
            ]
        }],
    }


def test_normalize_event_maps_espn_abbreviations_and_status():
    row = live_scores.normalize_event(_event(), 2026, 13)

    assert row["game_id"] == "2026_13_KC_LA"
    assert row["home"]["abbr"] == "LA"
    assert row["away"]["abbr"] == "KC"
    assert row["status"] == "Q2 7:31"
    assert row["state"] == "in"
    assert row["away"]["score"] == 13
    assert row["home"]["score"] == 10
    assert row["away"]["record"] == "7-5"
    assert row["winner_abbr"] is None


def test_normalize_event_uses_winner_flag_for_final_games():
    row = live_scores.normalize_event(_event(state="post", description="Final"), 2026, 13)

    assert row["state"] == "post"
    assert row["status"] == "Final"
    assert row["winner_abbr"] == "KC"


def test_build_payload_uses_espn_weekly_scoreboard(monkeypatch):
    captured = {}

    def fake_get(url, params, headers, timeout):
        captured.update(url=url, params=params, headers=headers, timeout=timeout)
        return FakeResponse({"events": [_event()]})

    monkeypatch.setattr(live_scores.requests, "get", fake_get)

    payload = live_scores.build_payload(2026, 13, timeout=4)

    assert captured["url"] == live_scores.SCOREBOARD_URL
    assert captured["params"] == {
        "dates": "2026", "week": "13", "seasontype": "2", "limit": "200"
    }
    assert captured["headers"]["User-Agent"].startswith("GridironML")
    assert captured["timeout"] == 4
    assert payload["season"] == 2026
    assert payload["week"] == 13
    assert payload["source"] == "ESPN public scoreboard"
    assert payload["generated_at"].endswith("Z")
    assert [game["game_id"] for game in payload["games"]] == ["2026_13_KC_LA"]


def test_write_payload_is_valid_json(tmp_path):
    payload = {"season": 2026, "week": 13, "games": []}
    out = tmp_path / "live-scores.json"

    assert live_scores.write_payload(payload, out) == out
    assert json.loads(out.read_text(encoding="utf-8")) == payload
    assert not (tmp_path / "live-scores.json.tmp").exists()

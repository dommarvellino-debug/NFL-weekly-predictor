"""Poll ESPN's public NFL scoreboard for live game status and scores.

This is a *score display feed*, not a prediction model. It never changes the
published pre-game probabilities in ``predictions.json``. Scores are shown
alongside those frozen picks so the dashboard stays current during a game.

ESPN's site API needs no key and is the same kind of structured feed that
powers public sports widgets. Google's live score cards have no stable public
API, so scraping Google Search would be brittle.

Run via the web server:  uvicorn src.live:app
Direct check:            python -m src.live_scores --week 13
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
WEB_DATA = ROOT / "web" / "data"
LIVE_SCORES_PATH = WEB_DATA / "live-scores.json"
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
USER_AGENT = "GridironML/1.0 (NFL dashboard; public scoreboard)"

# ESPN and nflverse use a few different franchise abbreviations.
ABBR_ALIASES = {
    "LAR": "LA",   # Los Angeles Rams
    "LVR": "LV",   # Las Vegas Raiders
    "WSH": "WAS",  # Washington Commanders
}


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def normalize_abbr(value: str | None) -> str:
    abbr = str(value or "").upper()
    return ABBR_ALIASES.get(abbr, abbr)


def _score(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _competitor(row: dict) -> dict:
    team = row.get("team", {}) or {}
    abbr = normalize_abbr(team.get("abbreviation"))
    return {
        "abbr": abbr,
        "name": team.get("displayName") or team.get("name") or abbr,
        "score": _score(row.get("score")),
        "record": next(
            (r.get("summary") for r in row.get("records", []) if r.get("summary")),
            None,
        ),
        "winner": bool(row.get("winner")),
        "logo": team.get("logo"),
    }


def normalize_event(event: dict, season: int, week: int) -> dict:
    """Convert one ESPN event into a compact, UI-ready score row."""
    status = event.get("status", {}) or {}
    status_type = status.get("type", {}) or {}
    competitors = {
        row.get("homeAway"): _competitor(row)
        for row in (event.get("competitions", [{}])[0].get("competitors", []) or [])
    }
    home = competitors.get("home", _competitor({}))
    away = competitors.get("away", _competitor({}))

    state = status_type.get("state") or "pre"
    winner = None
    if state == "post":
        if home["winner"]:
            winner = home["abbr"]
        elif away["winner"]:
            winner = away["abbr"]
        elif home["score"] is not None and away["score"] is not None:
            if home["score"] > away["score"]:
                winner = home["abbr"]
            elif away["score"] > home["score"]:
                winner = away["abbr"]

    period = status.get("period")
    clock = status.get("displayClock") or ""
    if state == "in":
        detail = status_type.get("detail")
        status_text = f"Q{period} {clock}".strip() if period else (detail or "Live")
    else:
        status_text = status_type.get("description") or status_type.get("detail") or state

    return {
        "espn_id": str(event.get("id") or ""),
        "game_id": f"{season}_{week}_{away['abbr']}_{home['abbr']}",
        "start_time": event.get("date"),
        "state": state,
        "status": status_text,
        "period": int(period) if isinstance(period, (int, float)) else None,
        "clock": clock,
        "away": away,
        "home": home,
        "winner_abbr": winner,
    }


def build_payload(season: int, week: int, timeout: float = 10.0) -> dict:
    """Fetch the current week's ESPN scoreboard and normalize it."""
    response = requests.get(
        SCOREBOARD_URL,
        params={"dates": str(season), "week": str(week), "seasontype": "2", "limit": "200"},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    events = (response.json() or {}).get("events", []) or []
    games = [normalize_event(event, season, week) for event in events]
    games.sort(key=lambda game: game.get("start_time") or "")
    return {
        "source": "ESPN public scoreboard",
        "source_url": SCOREBOARD_URL,
        "season": season,
        "week": week,
        "generated_at": _utc_now(),
        "games": games,
    }


def write_payload(payload: dict, path: Path = LIVE_SCORES_PATH) -> Path:
    """Write the score feed atomically so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)
    return path


def refresh(season: int, week: int, path: Path = LIVE_SCORES_PATH) -> dict:
    payload = build_payload(season, week)
    write_payload(payload, path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--json", type=Path, default=LIVE_SCORES_PATH)
    args = parser.parse_args()

    payload = refresh(args.season, args.week, args.json)
    live = sum(1 for game in payload["games"] if game["state"] == "in")
    final = sum(1 for game in payload["games"] if game["state"] == "post")
    print(
        f"{payload['season']} Week {payload['week']}: "
        f"{live} live, {final} final, {len(payload['games'])} total"
    )
    for game in payload["games"]:
        if game["state"] == "pre":
            continue
        print(
            f"  {game['status']:<14} {game['away']['abbr']} {game['away']['score']} "
            f"@ {game['home']['abbr']} {game['home']['score']}"
        )
    print(f"Saved live scores -> {args.json}")


if __name__ == "__main__":
    main()

"""Always-on web server for the GridironML dashboard.

Run locally:  uvicorn src.live:app --reload --port 8000
Run in prod:  uvicorn src.live:app --host 0.0.0.0 --port $PORT

The app serves ``web/`` as static files and refreshes its JSON exports in the
background. Results are graded frequently. Predictions are checked less often
and are generated only for a newer, fully unplayed week — a started week is
never silently revised with post-game information.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src import data as nfl_data
from src import live_scores, pick_results, predict

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
WEB_DATA_DIR = WEB_DIR / "data"
PREDICTIONS_PATH = WEB_DATA_DIR / "predictions.json"
RESULTS_PATH = WEB_DATA_DIR / "pick-results.json"
METRICS_PATH = WEB_DATA_DIR / "model-metrics.json"
LIVE_SCORES_PATH = WEB_DATA_DIR / "live-scores.json"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


SEASON = _env_int("LIVE_SEASON", predict.SEASON)
RESULTS_INTERVAL = max(60, _env_int("LIVE_RESULTS_INTERVAL_SECONDS", 300))
PREDICTIONS_INTERVAL = max(300, _env_int("LIVE_PREDICTIONS_INTERVAL_SECONDS", 21600))
LIVE_SCORES_INTERVAL = max(15, _env_int("LIVE_SCORES_INTERVAL_SECONDS", 30))
AUTOSTART = _env_flag("LIVE_AUTOSTART", True)

logger = logging.getLogger("nfl.live")
_lock = threading.RLock()
_tasks: list[asyncio.Task] = []

state: dict[str, Any] = {
    "service": "GridironML live server",
    "mode": "live" if AUTOSTART else "manual",
    "season": SEASON,
    "results_interval_seconds": RESULTS_INTERVAL,
    "predictions_interval_seconds": PREDICTIONS_INTERVAL,
    "live_scores_interval_seconds": LIVE_SCORES_INTERVAL,
    "started": False,
    "last_results_refresh": None,
    "last_predictions_check": None,
    "last_predictions_generated": None,
    "last_live_scores_refresh": None,
    "last_live_scores_week": None,
    "last_prediction": None,
    "last_results_summary": None,
    "results_error": None,
    "predictions_error": None,
    "live_scores_error": None,
}


def _utc_now() -> str:
    from datetime import datetime, timezone

    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _read_json(path: Path) -> dict:
    with _lock:
        return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _prediction_identity(payload: dict | None) -> dict | None:
    if not payload:
        return None
    return {
        "season": payload.get("season"),
        "week": payload.get("week"),
        "generated_at": payload.get("generated_at"),
    }


def _sync_file_state() -> None:
    """Mirror the exported files into /api/status without any network access."""
    with _lock:
        if PREDICTIONS_PATH.is_file():
            state["last_prediction"] = _prediction_identity(_read_json(PREDICTIONS_PATH))
        if RESULTS_PATH.is_file():
            results = _read_json(RESULTS_PATH)
            state["last_results_summary"] = results.get("summary")


def refresh_results() -> dict:
    """Grade the published slate against current scores and export the report."""
    try:
        with _lock:
            report = pick_results.build_results()
            pick_results.write_results(report, RESULTS_PATH)
        state["last_results_refresh"] = _utc_now()
        state["last_results_summary"] = report["summary"]
        state["results_error"] = None
        return report
    except Exception as exc:
        state["results_error"] = str(exc)
        raise


def refresh_predictions_if_needed() -> dict | None:
    """Publish a new slate only when a newer week is completely unplayed.

    If the published week has started, ``upcoming_week`` still points at it and
    we do nothing. If a later week has even one final score, we also do nothing:
    that slate has begun and must not be rebuilt with post-game information.
    """
    try:
        published = _read_json(PREDICTIONS_PATH) if PREDICTIONS_PATH.is_file() else None
        schedule = nfl_data.load_schedules(SEASON)
        upcoming = predict.upcoming_week(schedule)
        state["last_predictions_check"] = _utc_now()

        published_season = None
        published_week = None
        if published:
            try:
                published_season = int(published["season"])
                published_week = int(published["week"])
            except (KeyError, TypeError, ValueError):
                published_season = None
                published_week = None

        if (
            published_season == SEASON
            and published_week is not None
            and published_week >= upcoming
        ):
            state["last_prediction"] = _prediction_identity(published)
            state["predictions_error"] = None
            return None

        target_week = schedule[schedule["week"] == upcoming]
        if target_week.empty or target_week["home_score"].notna().any():
            logger.info(
                "Skipping prediction generation: %s week %s has already started",
                SEASON,
                upcoming,
            )
            state["last_prediction"] = _prediction_identity(published)
            state["predictions_error"] = None
            return None

        artifact = predict.load_model()
        picks = predict.generate_week_predictions(
            week=upcoming, season=SEASON, artifact=artifact
        )
        payload = predict.to_json(picks, upcoming, SEASON, artifact)
        with _lock:
            _write_json(PREDICTIONS_PATH, payload)
            predict.write_model_metrics(artifact)

        state["last_predictions_generated"] = _utc_now()
        state["last_prediction"] = _prediction_identity(payload)
        state["predictions_error"] = None
        logger.info("Published %s week %s predictions", SEASON, upcoming)
        return payload
    except Exception as exc:
        state["predictions_error"] = str(exc)
        raise


def _scoreboard_week() -> int:
    """Use the published slate's week; fall back to the upcoming week."""
    if PREDICTIONS_PATH.is_file():
        try:
            return int(_read_json(PREDICTIONS_PATH)["week"])
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            pass
    return predict.upcoming_week(nfl_data.load_schedules(SEASON))


def refresh_live_scores() -> dict:
    """Poll ESPN for current scores without touching any model prediction."""
    try:
        week = _scoreboard_week()
        payload = live_scores.refresh(SEASON, week, LIVE_SCORES_PATH)
        state["last_live_scores_refresh"] = _utc_now()
        state["last_live_scores_week"] = week
        state["live_scores_error"] = None
        return payload
    except Exception as exc:
        state["live_scores_error"] = str(exc)
        raise


async def async_refresh_results() -> dict:
    return await asyncio.to_thread(refresh_results)


async def async_refresh_predictions() -> dict | None:
    payload = await asyncio.to_thread(refresh_predictions_if_needed)
    if payload is not None:
        # A fresh slate needs a fresh results file (all games pending).
        await async_refresh_results()
    return payload


async def async_refresh_live_scores() -> dict:
    return await asyncio.to_thread(refresh_live_scores)


async def _periodic(name: str, interval: int, job) -> None:
    while True:
        try:
            await job()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("%s refresh failed", name)
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["started"] = True
    _sync_file_state()
    if AUTOSTART and not _tasks:
        _tasks.extend(
            [
                asyncio.create_task(
                    _periodic("results", RESULTS_INTERVAL, async_refresh_results),
                    name="nfl-results-refresh",
                ),
                asyncio.create_task(
                    _periodic(
                        "predictions",
                        PREDICTIONS_INTERVAL,
                        async_refresh_predictions,
                    ),
                    name="nfl-predictions-refresh",
                ),
                asyncio.create_task(
                    _periodic(
                        "live scores",
                        LIVE_SCORES_INTERVAL,
                        async_refresh_live_scores,
                    ),
                    name="nfl-live-scores-refresh",
                ),
            ]
        )
    try:
        yield
    finally:
        for task in list(_tasks):
            task.cancel()
        if _tasks:
            await asyncio.gather(*_tasks, return_exceptions=True)
        _tasks.clear()
        state["started"] = False


app = FastAPI(
    title="GridironML Live",
    description="Always-on NFL prediction dashboard with background refresh.",
    lifespan=lifespan,
)


@app.middleware("http")
async def no_store_api(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _json_response(path: Path, label: str) -> FileResponse:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"{label} not generated yet")
    return FileResponse(path, media_type="application/json")


@app.get("/api/status", tags=["api"])
def get_status() -> dict:
    _sync_file_state()
    return dict(state)


@app.get("/api/predictions", tags=["api"])
def get_predictions() -> FileResponse:
    return _json_response(PREDICTIONS_PATH, "Predictions")


@app.get("/api/results", tags=["api"])
def get_results() -> FileResponse:
    return _json_response(RESULTS_PATH, "Pick results")


@app.get("/api/metrics", tags=["api"])
def get_metrics() -> FileResponse:
    return _json_response(METRICS_PATH, "Model metrics")


@app.get("/api/live-scores", tags=["api"])
def get_live_scores() -> FileResponse:
    return _json_response(LIVE_SCORES_PATH, "Live scores")


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

"""Offline tests for the Kaggle cache fallback."""

import kagglehub
import pytest

from src import kaggle_cache


def test_dataset_dir_prefers_live_download(monkeypatch, tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    monkeypatch.setattr(kagglehub, "dataset_download", lambda handle: str(live))

    assert kaggle_cache.dataset_dir("owner/data", tmp_path / "cache") == live


def test_dataset_dir_uses_newest_cached_version_when_offline(monkeypatch, tmp_path):
    root = tmp_path / "cache"
    versions = root / "owner" / "data" / "versions"
    for version, filename in (("18", "old.csv"), ("19", "new.csv")):
        folder = versions / version
        folder.mkdir(parents=True)
        (folder / filename).write_text("data", encoding="utf-8")

    def offline(handle):
        raise ConnectionError("api.kaggle.com unreachable")

    monkeypatch.setattr(kagglehub, "dataset_download", offline)

    with pytest.warns(RuntimeWarning, match="cached dataset"):
        result = kaggle_cache.dataset_dir("owner/data", root)

    assert result == versions / "19"


def test_dataset_dir_reraises_when_offline_and_no_cache(monkeypatch, tmp_path):
    def offline(handle):
        raise ConnectionError("api.kaggle.com unreachable")

    monkeypatch.setattr(kagglehub, "dataset_download", offline)

    with pytest.raises(ConnectionError):
        kaggle_cache.dataset_dir("owner/data", tmp_path / "empty")

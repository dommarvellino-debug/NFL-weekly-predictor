"""Locate Kaggle datasets with an offline cache fallback.

``kagglehub.dataset_download`` resolves the current dataset version through the
Kaggle API on every call. When that API is unreachable but the dataset was
downloaded before, we can still use the newest cached version instead of
failing the whole pipeline.
"""

from __future__ import annotations

import warnings
from pathlib import Path

DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "kagglehub" / "datasets"


def cached_dataset_dir(handle: str, cache_root: Path = DEFAULT_CACHE_ROOT) -> Path | None:
    """Return the newest cached version directory for ``handle``, if any."""
    owner, name = handle.split("/", 1)
    versions_root = Path(cache_root) / owner / name / "versions"
    if not versions_root.is_dir():
        return None

    candidates = [
        path for path in versions_root.iterdir()
        if path.is_dir() and any(path.iterdir())
    ]
    if not candidates:
        return None

    def version_key(path: Path) -> int:
        return int(path.name) if path.name.isdigit() else -1

    return max(candidates, key=version_key)


def dataset_dir(handle: str, cache_root: Path = DEFAULT_CACHE_ROOT) -> Path:
    """Download a Kaggle dataset, falling back to the local cache if offline."""
    try:
        import kagglehub  # lazy: importing this module needs no Kaggle access

        return Path(kagglehub.dataset_download(handle))
    except Exception as exc:
        cached = cached_dataset_dir(handle, cache_root)
        if cached is None:
            raise
        warnings.warn(
            f"Kaggle API unavailable ({exc}); using cached dataset {cached}",
            RuntimeWarning,
            stacklevel=2,
        )
        return cached

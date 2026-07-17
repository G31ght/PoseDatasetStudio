"""Workspace-level video sampling settings for the automatic inbox pipeline."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .import_service import DatasetWorkspace


DEFAULT_SAMPLE_INTERVAL_SECONDS = 2.0
MIN_SAMPLE_INTERVAL_SECONDS = 0.25
MAX_SAMPLE_INTERVAL_SECONDS = 60.0


@dataclass(frozen=True)
class SamplingSettings:
    """A stable seconds-per-frame setting, stored independently from review settings."""

    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        interval = float(self.sample_interval_seconds)
        if not math.isfinite(interval) or not MIN_SAMPLE_INTERVAL_SECONDS <= interval <= MAX_SAMPLE_INTERVAL_SECONDS:
            raise ValueError(
                f"sample interval must be between {MIN_SAMPLE_INTERVAL_SECONDS:g} and "
                f"{MAX_SAMPLE_INTERVAL_SECONDS:g} seconds"
            )
        object.__setattr__(self, "sample_interval_seconds", interval)

    @property
    def sample_fps(self) -> float:
        return 1.0 / self.sample_interval_seconds


class SamplingSettingsService:
    """Persist the small setting file once; never inspect video files to discover it."""

    FILE_NAME = "sampling_settings.json"

    def __init__(self, workspace: DatasetWorkspace) -> None:
        self.workspace = workspace

    @property
    def path(self) -> Path:
        return self.workspace.root / self.FILE_NAME

    def load(self) -> SamplingSettings:
        if not self.path.is_file():
            return SamplingSettings()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("settings must be a JSON object")
            return SamplingSettings(payload.get("sample_interval_seconds", DEFAULT_SAMPLE_INTERVAL_SECONDS))
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid sampling settings: {self.path} ({exc})") from exc

    def save(self, sample_interval_seconds: float) -> SamplingSettings:
        settings = SamplingSettings(sample_interval_seconds)
        self.path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "sample_interval_seconds": settings.sample_interval_seconds,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return settings

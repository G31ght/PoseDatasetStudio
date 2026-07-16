"""SQLite repository for local sources, extracted frames, and annotation history."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..domain.annotations import AnnotationRevision, RevisionKind
from ..domain.serialization import revision_from_dict, revision_to_dict


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    source_path: str
    source_kind: str
    display_name: str


@dataclass(frozen=True)
class FrameRecord:
    frame_id: str
    source_id: str
    image_path: str
    timestamp_ms: int | None
    width: int
    height: int


class DatasetRepository:
    """Owns the small local database; source files themselves remain on disk."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    display_name TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES sources(source_id),
                    image_path TEXT NOT NULL,
                    timestamp_ms INTEGER,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    revision_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL REFERENCES frames(frame_id),
                    revision_kind TEXT NOT NULL,
                    parent_revision_id TEXT,
                    created_at TEXT NOT NULL,
                    author TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_frames_source ON frames(source_id);
                CREATE INDEX IF NOT EXISTS idx_revisions_frame ON revisions(frame_id, created_at);
                """
            )

    def add_source(self, source: SourceRecord) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO sources(source_id, source_path, source_kind, display_name) VALUES (?, ?, ?, ?)",
                (source.source_id, source.source_path, source.source_kind, source.display_name),
            )

    def source(self, source_id: str) -> SourceRecord | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM sources WHERE source_id = ?", (source_id,)).fetchone()
        return _source_from_row(row) if row is not None else None

    def source_for_path(self, source_path: str | Path) -> SourceRecord | None:
        """Return the source previously registered for this exact local path."""
        canonical_path = str(Path(source_path).expanduser().resolve())
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM sources WHERE source_path = ?", (canonical_path,)).fetchone()
        return _source_from_row(row) if row is not None else None

    def add_frame(self, frame: FrameRecord) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO frames(frame_id, source_id, image_path, timestamp_ms, width, height)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (frame.frame_id, frame.source_id, frame.image_path, frame.timestamp_ms, frame.width, frame.height),
            )

    def frames_for_source(self, source_id: str) -> list[FrameRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM frames WHERE source_id = ? ORDER BY timestamp_ms, frame_id", (source_id,)
            ).fetchall()
        return [_frame_from_row(row) for row in rows]

    def frame(self, frame_id: str) -> FrameRecord | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM frames WHERE frame_id = ?", (frame_id,)).fetchone()
        return _frame_from_row(row) if row is not None else None

    def append_revision(self, revision: AnnotationRevision) -> None:
        if self.frame(revision.annotation.frame_id) is None:
            raise ValueError(f"Unknown frame: {revision.annotation.frame_id}")
        payload = json.dumps(revision_to_dict(revision), ensure_ascii=False, separators=(",", ":"))
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO revisions(
                       revision_id, frame_id, revision_kind, parent_revision_id, created_at, author, payload_json
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    revision.revision_id,
                    revision.annotation.frame_id,
                    revision.kind.value,
                    revision.parent_revision_id,
                    revision.created_at.isoformat(),
                    revision.author,
                    payload,
                ),
            )

    def revisions_for_frame(self, frame_id: str) -> list[AnnotationRevision]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload_json FROM revisions WHERE frame_id = ? ORDER BY created_at, revision_id", (frame_id,)
            ).fetchall()
        return [revision_from_dict(json.loads(row["payload_json"])) for row in rows]

    def latest_revision(self, frame_id: str, kind: RevisionKind | None = None) -> AnnotationRevision | None:
        query = "SELECT payload_json FROM revisions WHERE frame_id = ?"
        values: list[str] = [frame_id]
        if kind is not None:
            query += " AND revision_kind = ?"
            values.append(kind.value)
        query += " ORDER BY created_at DESC, revision_id DESC LIMIT 1"
        with self._connect() as connection:
            row = connection.execute(query, values).fetchone()
        return revision_from_dict(json.loads(row["payload_json"])) if row is not None else None

    def revision(self, revision_id: str) -> AnnotationRevision | None:
        with self._connect() as connection:
            row = connection.execute("SELECT payload_json FROM revisions WHERE revision_id = ?", (revision_id,)).fetchone()
        return revision_from_dict(json.loads(row["payload_json"])) if row is not None else None

    def iter_frames(self) -> Iterator[FrameRecord]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM frames ORDER BY source_id, timestamp_ms, frame_id").fetchall()
        yield from (_frame_from_row(row) for row in rows)


def _source_from_row(row: sqlite3.Row) -> SourceRecord:
    return SourceRecord(
        source_id=row["source_id"],
        source_path=row["source_path"],
        source_kind=row["source_kind"],
        display_name=row["display_name"],
    )


def _frame_from_row(row: sqlite3.Row) -> FrameRecord:
    return FrameRecord(
        frame_id=row["frame_id"],
        source_id=row["source_id"],
        image_path=row["image_path"],
        timestamp_ms=row["timestamp_ms"],
        width=row["width"],
        height=row["height"],
    )

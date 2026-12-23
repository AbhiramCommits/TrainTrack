"""Content-addressed artifact store with dedupe and lineage metadata."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.orm import Session

from traintrack.config import settings
from traintrack.models.artifact import Artifact

CHUNK_SIZE = 1024 * 1024


class ArtifactStore:
    """Files addressed by sha256: ``<root>/<aa>/<sha256>``.

    Writes are idempotent: an identical digest is stored once and the existing
    row's ``ref_count``/``bytes_saved`` are updated.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or settings().artifact_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, sha256: str) -> Path:
        """Return the on-disk path for a digest."""
        if len(sha256) != 64:
            raise ValueError("sha256 must be 64 hex characters")
        return self.root / sha256[:2] / sha256

    def _hash_file(self, source: Path) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        with source.open("rb") as handle:
            while chunk := handle.read(CHUNK_SIZE):
                digest.update(chunk)
                size += len(chunk)
        return digest.hexdigest(), size

    def write_bytes(
        self,
        data: bytes,
        *,
        kind: str,
        session: Session,
        run_id: uuid.UUID | None = None,
        dataset_snapshot_id: uuid.UUID | None = None,
        parent_sha: str | None = None,
    ) -> Artifact:
        """Store a byte payload and record/reuse its artifact row."""
        sha256 = hashlib.sha256(data).hexdigest()
        target = self.path_for(sha256)
        deduped = target.exists()
        if not deduped:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(data)
            os.replace(temporary, target)
        return self._record(
            sha256=sha256,
            size=len(data),
            kind=kind,
            session=session,
            run_id=run_id,
            dataset_snapshot_id=dataset_snapshot_id,
            parent_sha=parent_sha,
            deduped=deduped,
        )

    def write_file(
        self,
        source: Path | str,
        *,
        kind: str,
        session: Session,
        run_id: uuid.UUID | None = None,
        dataset_snapshot_id: uuid.UUID | None = None,
        parent_sha: str | None = None,
    ) -> Artifact:
        """Store a file by streaming it into the content-addressed store."""
        source_path = Path(source)
        sha256, size = self._hash_file(source_path)
        target = self.path_for(sha256)
        deduped = target.exists()
        if not deduped:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            with source_path.open("rb") as reader, temporary.open("wb") as writer:
                self._copy(reader, writer)
            os.replace(temporary, target)
        return self._record(
            sha256=sha256,
            size=size,
            kind=kind,
            session=session,
            run_id=run_id,
            dataset_snapshot_id=dataset_snapshot_id,
            parent_sha=parent_sha,
            deduped=deduped,
        )

    @staticmethod
    def _copy(reader: BinaryIO, writer: BinaryIO) -> None:
        while chunk := reader.read(CHUNK_SIZE):
            writer.write(chunk)

    def _record(
        self,
        *,
        sha256: str,
        size: int,
        kind: str,
        session: Session,
        run_id: uuid.UUID | None,
        dataset_snapshot_id: uuid.UUID | None,
        parent_sha: str | None,
        deduped: bool,
    ) -> Artifact:
        existing = session.execute(
            select(Artifact).where(Artifact.sha256 == sha256)
        ).scalar_one_or_none()
        if existing is not None:
            existing.ref_count += 1
            existing.bytes_saved += size
            if existing.dataset_snapshot_id is None and dataset_snapshot_id is not None:
                existing.dataset_snapshot_id = dataset_snapshot_id
            if existing.run_id is None and run_id is not None:
                existing.run_id = run_id
            session.flush()
            return existing
        artifact = Artifact(
            sha256=sha256,
            kind=kind,
            size=size,
            uri=str(self.path_for(sha256)),
            run_id=run_id,
            dataset_snapshot_id=dataset_snapshot_id,
            parent_sha=parent_sha,
            ref_count=1,
            bytes_saved=size if deduped else 0,
        )
        session.add(artifact)
        session.flush()
        return artifact

    def read_bytes(self, sha256: str) -> bytes:
        """Read a stored artifact."""
        return self.path_for(sha256).read_bytes()

    def exists(self, sha256: str) -> bool:
        """Whether a digest is present on disk."""
        return self.path_for(sha256).exists()

    def stats(self) -> dict[str, int]:
        """Return stored blob count and total bytes on disk."""
        count = 0
        total = 0
        for path in self.root.glob("*/*"):
            if path.is_file() and not path.name.endswith(".tmp"):
                count += 1
                total += path.stat().st_size
        return {"blob_count": count, "total_bytes": total}

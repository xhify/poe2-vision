"""Shared image sample saving helpers.

The GUI and detection-failure paths both save raw frames for later labeling or
debugging. This module keeps image writing, metadata sidecars, and simple
duplicate suppression consistent across those paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import cv2


@dataclass(frozen=True)
class SampleSaveResult:
    """Result of a sample save attempt."""

    saved: bool
    image_path: Path | None = None
    metadata_path: Path | None = None
    skipped_reason: str | None = None
    signature: str | None = None


class SampleRecorder:
    """Save image frames with JSON metadata and optional duplicate skipping."""

    def __init__(self):
        self._last_signatures: dict[str, str] = {}

    def save_frame(
        self,
        frame: Any,
        output_dir: str | Path,
        *,
        kind: str,
        prefix: str,
        sequence: int | None = None,
        context: dict[str, Any] | None = None,
        skip_duplicate: bool = False,
        dedupe_scope: str | None = None,
    ) -> SampleSaveResult:
        """Save a frame as PNG plus a JSON sidecar.

        Args:
            frame: OpenCV-style image array.
            output_dir: Directory where the image and sidecar should be written.
            kind: Logical sample kind, e.g. ``yolo_capture`` or ``detection_failure``.
            prefix: Filename prefix and metadata source prefix.
            sequence: Optional capture sequence number for stable file ordering.
            context: Extra JSON metadata merged into the sidecar.
            skip_duplicate: Skip if this frame matches the previous frame in the scope.
            dedupe_scope: Scope key for duplicate tracking. Defaults to ``kind``.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        signature = self._frame_signature(frame)
        scope = dedupe_scope or kind
        if skip_duplicate and self._last_signatures.get(scope) == signature:
            return SampleSaveResult(
                saved=False,
                skipped_reason="duplicate",
                signature=signature,
            )

        captured_at = datetime.now(timezone.utc)
        stem = self._build_stem(prefix, captured_at, sequence)
        image_path = self._unique_path(output_path / f"{stem}.png")
        metadata_path = image_path.with_suffix(".json")

        if not cv2.imwrite(str(image_path), frame):
            return SampleSaveResult(
                saved=False,
                image_path=image_path,
                metadata_path=metadata_path,
                skipped_reason="write_failed",
                signature=signature,
            )

        metadata = {
            "schema_version": 1,
            "captured_at_utc": captured_at.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "source": {
                "kind": kind,
                "prefix": prefix,
                "sequence": sequence,
                "image_filename": image_path.name,
                "metadata_filename": metadata_path.name,
            },
            "frame": self._frame_info(frame),
            "signature": signature,
        }
        self._merge_metadata(metadata, context or {})

        metadata_path.write_text(
            json.dumps(self._json_safe(metadata), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        self._last_signatures[scope] = signature
        return SampleSaveResult(
            saved=True,
            image_path=image_path,
            metadata_path=metadata_path,
            signature=signature,
        )

    @staticmethod
    def _build_stem(prefix: str, captured_at: datetime, sequence: int | None) -> str:
        safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(prefix)).strip("_.-")
        if not safe_prefix:
            safe_prefix = "sample"
        timestamp = captured_at.strftime("%Y%m%d_%H%M%S_%f")
        if sequence is None:
            return f"{safe_prefix}_{timestamp}"
        return f"{safe_prefix}_{timestamp}_{sequence:04d}"

    @staticmethod
    def _unique_path(path: Path) -> Path:
        if not path.exists():
            return path

        for index in range(1, 1000):
            candidate = path.with_name(f"{path.stem}_{index:03d}{path.suffix}")
            if not candidate.exists():
                return candidate
        raise FileExistsError(f"Unable to allocate unique sample path under {path.parent}")

    @classmethod
    def _frame_signature(cls, frame: Any) -> str:
        digest = hashlib.blake2b(digest_size=16)
        shape = getattr(frame, "shape", None)
        dtype = getattr(frame, "dtype", None)
        digest.update(repr(shape).encode("utf-8", errors="replace"))
        digest.update(str(dtype).encode("utf-8", errors="replace"))

        try:
            payload = frame.tobytes()
        except Exception:
            payload = repr(frame).encode("utf-8", errors="replace")
        digest.update(payload)
        return digest.hexdigest()

    @staticmethod
    def _frame_info(frame: Any) -> dict[str, Any]:
        shape = getattr(frame, "shape", None)
        shape_list = list(shape) if shape is not None else None
        info = {
            "shape": shape_list,
            "dtype": str(getattr(frame, "dtype", "")) or None,
        }
        if shape_list and len(shape_list) >= 2:
            info["height"] = shape_list[0]
            info["width"] = shape_list[1]
            info["channels"] = shape_list[2] if len(shape_list) >= 3 else 1
        return info

    @classmethod
    def _merge_metadata(cls, metadata: dict[str, Any], context: dict[str, Any]) -> None:
        for key, value in context.items():
            if isinstance(value, dict) and isinstance(metadata.get(key), dict):
                metadata[key].update(value)
            else:
                metadata[key] = value

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): cls._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._json_safe(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return str(value)

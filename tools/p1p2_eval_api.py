"""Local HTTP API for the P1/P2 detection evaluation web UI."""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import test_p1p2_detection_dataset as evaluator

IMAGE_SUFFIXES = evaluator.IMAGE_SUFFIXES
SPLITS = ("train", "valid", "test")
DEFAULT_PORT = 8766


def _count_files(path: Path, suffixes: set[str] | None = None) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.iterdir() if item.is_file() and (suffixes is None or item.suffix.lower() in suffixes))


def describe_dataset(dataset_root: Path) -> dict[str, object]:
    """Return split image/label counts for a YOLO-style dataset."""
    splits = {}
    for split in SPLITS:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        splits[split] = {
            "images": _count_files(image_dir, IMAGE_SUFFIXES),
            "labels": _count_files(label_dir, {".txt"}),
            "image_dir": str(image_dir),
            "label_dir": str(label_dir),
            "available": image_dir.exists() and label_dir.exists(),
        }

    return {
        "dataset_root": str(dataset_root),
        "exists": dataset_root.exists(),
        "splits": splits,
    }


def resolve_project_file(path: Path) -> Path:
    """Resolve a requested file path and keep access inside the project tree."""
    candidate = path if path.is_absolute() else REPO_ROOT / path
    resolved = candidate.resolve()
    try:
        resolved.relative_to(REPO_ROOT.resolve())
    except ValueError as exc:
        raise ValueError("Only project-local files can be opened.") from exc
    if not resolved.is_file():
        raise ValueError(f"File not found: {path}")
    return resolved


def _as_list(value: object, default: list[str]) -> list[str]:
    if value is None:
        return default
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    if isinstance(value, str):
        return [value] if value else default
    return default


def _as_float(value: object, default: float) -> float:
    if value in (None, ""):
        return default
    return float(value)


def _as_int(value: object, default: int) -> int:
    if value in (None, ""):
        return default
    return int(value)


def build_eval_args(payload: dict[str, object]) -> argparse.Namespace:
    """Normalize a web request payload into evaluator-compatible args."""
    detectors = evaluator.validate_detectors(_as_list(payload.get("detectors"), ["color", "hybrid"]))

    output_dir = payload.get("outputDir") or f"docs/reports/p1p2_eval_web/run_{time.strftime('%Y%m%d_%H%M%S')}"
    model_path = payload.get("modelPath")
    return argparse.Namespace(
        dataset_root=Path(str(payload.get("datasetRoot") or evaluator.DEFAULT_DATASET_ROOT)),
        splits=_as_list(payload.get("splits"), ["valid"]),
        detectors=detectors,
        model_path=Path(str(model_path)) if model_path else None,
        template_p1=Path(str(payload.get("templateP1") or "template_p1.png")),
        template_p2=Path(str(payload.get("templateP2") or "template_p2.png")),
        template_threshold=_as_float(payload.get("templateThreshold"), 0.5),
        confidence=_as_float(payload.get("confidence"), 0.4),
        distance_threshold=_as_float(payload.get("distanceThreshold"), evaluator.DEFAULT_DISTANCE_THRESHOLD),
        warmup=_as_int(payload.get("warmup"), 3),
        output_dir=Path(str(output_dir)),
    )


def run_evaluation(payload: dict[str, object]) -> dict[str, object]:
    """Run selected detectors and return the summary plus output paths."""
    args = build_eval_args(payload)
    samples = evaluator.load_samples(args.dataset_root, tuple(args.splits))
    if not samples:
        raise ValueError(f"No labeled samples found under: {args.dataset_root}")

    detectors = evaluator.build_detectors(args)
    summaries: dict[str, object] = {}
    details: dict[str, object] = {}
    for name, detector in detectors.items():
        summary, detector_details = evaluator.evaluate_detector(
            name,
            detector,
            samples,
            args.distance_threshold,
            args.warmup,
        )
        summaries[name] = summary
        details[name] = detector_details

    report = {
        "dataset_root": str(args.dataset_root),
        "splits": list(args.splits),
        "distance_threshold_px": args.distance_threshold,
        "sample_count": len(samples),
        "algorithms": summaries,
    }
    summary_json, details_json, markdown = evaluator.save_reports(report, details, args.output_dir)
    return {
        "summary": report,
        "details": details,
        "paths": {
            "summaryJson": str(summary_json),
            "detailsJson": str(details_json),
            "markdown": str(markdown),
        },
    }


class P1P2EvalHandler(BaseHTTPRequestHandler):
    """Small JSON API handler for the React development UI."""

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        content_type, _ = mimetypes.guess_type(str(path))
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._send_json(HTTPStatus.NO_CONTENT, {})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        if parsed.path == "/api/dataset":
            query = parse_qs(parsed.query)
            dataset_root = Path(query.get("path", [str(evaluator.DEFAULT_DATASET_ROOT)])[0])
            self._send_json(HTTPStatus.OK, describe_dataset(dataset_root))
            return
        if parsed.path == "/api/image":
            try:
                query = parse_qs(parsed.query)
                image_path = resolve_project_file(Path(query.get("path", [""])[0]))
                if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                    raise ValueError("Requested file is not a supported image.")
                self._send_file(image_path)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            self._send_json(HTTPStatus.OK, run_evaluation(payload))
        except Exception as exc:  # Keep UI error reporting simple for local tool use.
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format: str, *args: object) -> None:
        print(f"[p1p2-eval-api] {self.address_string()} - {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), P1P2EvalHandler)
    print(f"P1/P2 eval API listening on http://{args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

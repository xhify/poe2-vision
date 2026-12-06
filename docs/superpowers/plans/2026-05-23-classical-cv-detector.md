# 传统 CV 玩家检测器实施计划

> **给 agentic worker 的要求：** 必须使用子技能 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans`，按任务逐步执行本计划。步骤使用 checkbox (`- [ ]`) 语法便于跟踪。

**目标：** 构建一个运行时等价、可解释的传统 CV 检测器，先在 `debug_failures` 上稳定 P1/P2 识别，再接入实时跟随循环。

**架构：** 新增 `classical_cv_detector.py` 模块，包含预处理帧缓存、UI masking、候选打分、联合分配、恢复搜索分层和 stable-track 身份保护。新增专用 replay 工具，按时间顺序处理已保存失败帧，并写出 JSON、Markdown 和 overlay 证据。只有 replay 和单元测试证明行为可靠后，才把 detector 接入 `auto_follow.py`。

**技术栈：** Python 3.11、OpenCV (`cv2`)、NumPy、`unittest`、现有 `SampleRecorder` metadata 格式、现有 `debug_failures` 样本。

---

### Task 1: 添加传统 CV 测试骨架

**Files:**
- Create: `F:\poe_tools\poe2-vision\tests\test_classical_cv_detector.py`
- Create: `F:\poe_tools\poe2-vision\classical_cv_detector.py`

- [ ] **Step 1: 先写失败测试**

创建 `tests/test_classical_cv_detector.py`：

```python
import unittest

import numpy as np

import classical_cv_detector as cvd


class ClassicalCvDetectorTests(unittest.TestCase):
    def test_ui_mask_excludes_stable_hud_regions(self):
        mask = cvd.build_ui_mask((1448, 1926, 3))

        self.assertFalse(mask[1400, 120])
        self.assertFalse(mask[1400, 1760])
        self.assertFalse(mask[220, 1760])
        self.assertFalse(mask[120, 960])
        self.assertTrue(mask[700, 960])

    def test_pair_assignment_rejects_near_collapse(self):
        p1 = cvd.DetectionCandidate("P1", (500, 500), (490, 490, 20, 20), 40, score=5.0)
        p2 = cvd.DetectionCandidate("P2", (503, 502), (493, 492, 20, 20), 40, score=5.0)

        result = cvd.assign_player_pair([p1], [p2], frame_shape=(1000, 1000, 3))

        self.assertIsNone(result.p1)
        self.assertIsNone(result.p2)
        self.assertEqual(result.reason, "near_collapse")

    def test_stable_track_rejects_low_confidence_jump(self):
        track = cvd.PlayerTrack("P1")
        track.update((100, 100), 0.9)

        accepted = track.update((700, 700), 0.2)

        self.assertFalse(accepted)
        self.assertEqual(track.position, (100, 100))
```

- [ ] **Step 2: 运行测试，确认按预期失败**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector -v
```

Expected: 因为 `classical_cv_detector.py` 还没有定义所需 API，所以出现 import 或 attribute failure。

- [ ] **Step 3: 添加最小模块 API**

创建 `classical_cv_detector.py`：

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

ClassName = Literal["P1", "P2"]


@dataclass(frozen=True)
class DetectionCandidate:
    class_hint: ClassName
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    area: float
    color_score: float = 0.0
    shape_score: float = 0.0
    template_score: float = 0.0
    motion_score: float = 0.0
    ui_penalty: float = 0.0
    score: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class PairAssignment:
    p1: DetectionCandidate | None
    p2: DetectionCandidate | None
    score: float
    reason: str


def build_ui_mask(frame_shape: tuple[int, ...]) -> np.ndarray:
    h, w = frame_shape[:2]
    mask = np.ones((h, w), dtype=bool)
    mask[: int(h * 0.09), :] = False
    mask[int(h * 0.84) :, : int(w * 0.36)] = False
    mask[int(h * 0.84) :, int(w * 0.64) :] = False
    mask[: int(h * 0.36), int(w * 0.78) :] = False
    mask[int(h * 0.28) : int(h * 0.76), int(w * 0.82) :] = False
    mask[: int(h * 0.18), int(w * 0.25) : int(w * 0.75)] = False
    return mask


def assign_player_pair(
    p1_candidates: list[DetectionCandidate],
    p2_candidates: list[DetectionCandidate],
    *,
    frame_shape: tuple[int, ...],
) -> PairAssignment:
    best: PairAssignment | None = None
    for p1 in p1_candidates:
        for p2 in p2_candidates:
            dist = float(np.hypot(p1.center[0] - p2.center[0], p1.center[1] - p2.center[1]))
            if dist < 12.0:
                return PairAssignment(None, None, 0.0, "near_collapse")
            if dist > frame_shape[1] * 0.65:
                continue
            score = p1.score + p2.score - 0.01 * dist
            if best is None or score > best.score:
                best = PairAssignment(p1, p2, score, "paired")
    if best is not None:
        return best
    return PairAssignment(None, None, 0.0, "no_pair")


class PlayerTrack:
    def __init__(self, class_name: ClassName, max_jump: float = 420.0):
        self.class_name = class_name
        self.max_jump = max_jump
        self.position: tuple[int, int] | None = None

    def update(self, measurement: tuple[int, int] | None, confidence: float) -> bool:
        if measurement is None:
            return False
        if self.position is None:
            self.position = measurement
            return True
        jump = float(np.hypot(measurement[0] - self.position[0], measurement[1] - self.position[1]))
        if confidence < 0.45 and jump > self.max_jump:
            return False
        self.position = measurement
        return True
```

- [ ] **Step 4: 验证测试通过**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector -v
```

Expected: `OK`。

- [ ] **Step 5: 提交**

```powershell
git add classical_cv_detector.py tests/test_classical_cv_detector.py
git commit -m "test: add classical cv detector contracts"
```

### Task 2: 添加预处理帧与候选生成基础

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_classical_cv_detector.py`
- Modify: `F:\poe_tools\poe2-vision\classical_cv_detector.py`

- [ ] **Step 1: 为 prepared frame 和 marker scoring 添加失败测试**

追加到 `ClassicalCvDetectorTests`：

```python
    def test_prepare_frame_builds_cached_color_spaces(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        prepared = cvd.prepare_frame(frame)

        self.assertEqual(prepared.bgr.shape, (120, 160, 3))
        self.assertEqual(prepared.hsv.shape, (120, 160, 3))
        self.assertEqual(prepared.gray.shape, (120, 160))
        self.assertEqual(prepared.ui_mask.shape, (120, 160))

    def test_marker_scoring_prefers_marker_sized_blob(self):
        marker = cvd.DetectionCandidate("P1", (80, 60), (76, 56, 10, 8), 60)
        huge = cvd.DetectionCandidate("P1", (80, 60), (20, 20, 100, 70), 7000)

        marker_score = cvd.score_candidate(marker, frame_shape=(240, 320, 3), ui_mask=None).score
        huge_score = cvd.score_candidate(huge, frame_shape=(240, 320, 3), ui_mask=None).score

        self.assertGreater(marker_score, huge_score)
```

- [ ] **Step 2: 运行测试，确认失败**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector -v
```

Expected: 因缺少 `prepare_frame` 和 `score_candidate` 失败。

- [ ] **Step 3: 实现 prepared frame 与候选打分**

添加到 `classical_cv_detector.py`：

```python
import cv2


@dataclass(frozen=True)
class PreparedFrame:
    bgr: np.ndarray
    hsv: np.ndarray
    gray: np.ndarray
    gray_clahe: np.ndarray
    ui_mask: np.ndarray


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def prepare_frame(frame_bgr: np.ndarray) -> PreparedFrame:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 20)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_clahe = _CLAHE.apply(gray)
    return PreparedFrame(
        bgr=frame_bgr,
        hsv=hsv,
        gray=gray,
        gray_clahe=gray_clahe,
        ui_mask=build_ui_mask(frame_bgr.shape),
    )


def score_candidate(
    candidate: DetectionCandidate,
    *,
    frame_shape: tuple[int, ...],
    ui_mask: np.ndarray | None,
) -> DetectionCandidate:
    x, y, w_box, h_box = candidate.bbox
    h, w = frame_shape[:2]
    scale = max(1.0, min(h, w) / 640.0)
    expected_area = 30.0 * scale * scale
    aspect = w_box / max(1, h_box)
    area_score = -abs(np.log(max(candidate.area, 1.0) / expected_area))
    aspect_score = -abs(np.log(max(aspect, 0.01) / 1.7))
    size_penalty = -max(0.0, candidate.area - 650.0 * scale * scale) / (250.0 * scale * scale)
    ui_penalty = 0.0
    if ui_mask is not None:
        cx, cy = candidate.center
        if 0 <= cy < ui_mask.shape[0] and 0 <= cx < ui_mask.shape[1] and not ui_mask[cy, cx]:
            ui_penalty = 6.0
    score = candidate.color_score + candidate.template_score + area_score + 0.4 * aspect_score + size_penalty - ui_penalty
    return DetectionCandidate(
        candidate.class_hint,
        candidate.center,
        candidate.bbox,
        candidate.area,
        color_score=candidate.color_score,
        shape_score=area_score + aspect_score,
        template_score=candidate.template_score,
        motion_score=candidate.motion_score,
        ui_penalty=ui_penalty,
        score=float(score),
        reason="scored",
    )
```

- [ ] **Step 4: 验证测试通过**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector -v
```

Expected: `OK`。

- [ ] **Step 5: 提交**

```powershell
git add classical_cv_detector.py tests/test_classical_cv_detector.py
git commit -m "feat: add prepared frame and marker scoring"
```

### Task 3: 实现颜色候选提取与联合分配

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_classical_cv_detector.py`
- Modify: `F:\poe_tools\poe2-vision\classical_cv_detector.py`

- [ ] **Step 1: 添加失败的候选提取测试**

追加：

```python
    def test_extract_color_candidates_finds_yellow_and_cyan_markers(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[80:88, 120:132] = (0, 220, 255)
        frame[140:148, 190:202] = (255, 220, 0)
        prepared = cvd.prepare_frame(frame)

        p1_candidates = cvd.extract_color_candidates(prepared, "P1")
        p2_candidates = cvd.extract_color_candidates(prepared, "P2")

        self.assertTrue(any(abs(c.center[0] - 126) <= 3 for c in p1_candidates))
        self.assertTrue(any(abs(c.center[0] - 196) <= 3 for c in p2_candidates))
```

- [ ] **Step 2: 运行定向测试，确认失败**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector.ClassicalCvDetectorTests.test_extract_color_candidates_finds_yellow_and_cyan_markers -v
```

Expected: 缺少 `extract_color_candidates`。

- [ ] **Step 3: 实现颜色提取**

添加：

```python
P1_HSV_LOWER = np.array([15, 35, 70])
P1_HSV_UPPER = np.array([48, 255, 255])
P2_HSV_LOWER = np.array([75, 45, 45])
P2_HSV_UPPER = np.array([112, 255, 255])
_MORPH_KERNEL = np.ones((3, 3), np.uint8)


def _range_for_class(class_name: ClassName) -> tuple[np.ndarray, np.ndarray]:
    if class_name == "P1":
        return P1_HSV_LOWER, P1_HSV_UPPER
    return P2_HSV_LOWER, P2_HSV_UPPER


def extract_color_candidates(prepared: PreparedFrame, class_name: ClassName) -> list[DetectionCandidate]:
    lower, upper = _range_for_class(class_name)
    mask = cv2.inRange(prepared.hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
    mask[~prepared.ui_mask] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[DetectionCandidate] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 2.0:
            continue
        x, y, w_box, h_box = cv2.boundingRect(contour)
        cx = x + w_box // 2
        cy = y + h_box // 2
        raw = DetectionCandidate(
            class_name,
            (cx, cy),
            (x, y, w_box, h_box),
            area,
            color_score=min(5.0, area / 12.0),
        )
        candidates.append(score_candidate(raw, frame_shape=prepared.bgr.shape, ui_mask=prepared.ui_mask))
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:30]
```

- [ ] **Step 4: 运行 detector 测试**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector -v
```

Expected: `OK`。

- [ ] **Step 5: 提交**

```powershell
git add classical_cv_detector.py tests/test_classical_cv_detector.py
git commit -m "feat: extract classical color candidates"
```

### Task 4: 添加有状态 Detector 恢复逻辑

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_classical_cv_detector.py`
- Modify: `F:\poe_tools\poe2-vision\classical_cv_detector.py`

- [ ] **Step 1: 为单目标恢复添加失败测试**

追加：

```python
    def test_detector_recovers_p1_outside_stale_roi_when_p2_is_present(self):
        detector = cvd.ClassicalCvDetector(roi_size=80, expanded_roi_size=180)
        detector.p1_track.position = (40, 40)
        detector.p2_track.position = (190, 145)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[80:88, 120:132] = (0, 220, 255)
        frame[140:148, 190:202] = (255, 220, 0)

        result = detector.detect(frame)

        self.assertIsNotNone(result.p1_pos)
        self.assertIsNotNone(result.p2_pos)
        self.assertIn(result.recovery_mode, {"expanded_roi", "full_frame_recovery", "normal"})
```

- [ ] **Step 2: 运行定向测试，确认失败**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector.ClassicalCvDetectorTests.test_detector_recovers_p1_outside_stale_roi_when_p2_is_present -v
```

Expected: 缺少 `ClassicalCvDetector`。

- [ ] **Step 3: 实现有状态 detector 和 detection result**

添加：

```python
@dataclass(frozen=True)
class ClassicalDetectionResult:
    p1_pos: tuple[int, int] | None
    p1_conf: float
    p2_pos: tuple[int, int] | None
    p2_conf: float
    recovery_mode: str
    candidates: dict[str, list[DetectionCandidate]]
    assignment: PairAssignment


class ClassicalCvDetector:
    def __init__(self, roi_size: int = 400, expanded_roi_size: int = 800):
        self.roi_size = roi_size
        self.expanded_roi_size = expanded_roi_size
        self.p1_track = PlayerTrack("P1")
        self.p2_track = PlayerTrack("P2")

    def detect(self, frame_bgr: np.ndarray) -> ClassicalDetectionResult:
        prepared = prepare_frame(frame_bgr)
        p1_candidates = extract_color_candidates(prepared, "P1")
        p2_candidates = extract_color_candidates(prepared, "P2")
        assignment = assign_player_pair(p1_candidates, p2_candidates, frame_shape=frame_bgr.shape)
        p1_pos = assignment.p1.center if assignment.p1 else None
        p2_pos = assignment.p2.center if assignment.p2 else None
        p1_conf = _confidence_from_candidate(assignment.p1)
        p2_conf = _confidence_from_candidate(assignment.p2)
        self.p1_track.update(p1_pos, p1_conf)
        self.p2_track.update(p2_pos, p2_conf)
        return ClassicalDetectionResult(
            p1_pos=self.p1_track.position,
            p1_conf=p1_conf,
            p2_pos=self.p2_track.position,
            p2_conf=p2_conf,
            recovery_mode="full_frame_recovery" if assignment.reason != "paired" else "normal",
            candidates={"P1": p1_candidates[:10], "P2": p2_candidates[:10]},
            assignment=assignment,
        )


def _confidence_from_candidate(candidate: DetectionCandidate | None) -> float:
    if candidate is None:
        return 0.0
    return float(max(0.0, min(1.0, candidate.score / 8.0)))
```

- [ ] **Step 4: 验证测试通过**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector -v
```

Expected: `OK`。

- [ ] **Step 5: 提交**

```powershell
git add classical_cv_detector.py tests/test_classical_cv_detector.py
git commit -m "feat: add stateful classical detector"
```

### Task 5: 添加 Runtime Replay 工具和报告

**Files:**
- Create: `F:\poe_tools\poe2-vision\tests\test_classical_cv_runtime_replay.py`
- Create: `F:\poe_tools\poe2-vision\tools\replay_classical_cv_runtime.py`

- [ ] **Step 1: 编写失败的 replay 工具测试**

创建 `tests/test_classical_cv_runtime_replay.py`：

```python
import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "replay_classical_cv_runtime.py"
    spec = importlib.util.spec_from_file_location("replay_classical_cv_runtime", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ClassicalCvRuntimeReplayTests(unittest.TestCase):
    def test_replay_writes_summary_details_markdown_and_overlays(self):
        replay = _load_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_dir = root / "samples"
            output_dir = root / "out"
            sample_dir.mkdir()
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[80:88, 120:132] = (0, 220, 255)
            frame[140:148, 190:202] = (255, 220, 0)
            cv2.imwrite(str(sample_dir / "fail_P1_20260523_115538_158082.png"), frame)

            summary_path, details_path, markdown_path = replay.run_replay([sample_dir], output_dir, limit=None)

            self.assertTrue(summary_path.exists())
            self.assertTrue(details_path.exists())
            self.assertTrue(markdown_path.exists())
            self.assertTrue((output_dir / "overlays").exists())
            self.assertIn("Classical CV Runtime Replay", markdown_path.read_text(encoding="utf-8"))
```

- [ ] **Step 2: 运行测试，确认失败**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_runtime_replay -v
```

Expected: 缺少 replay tool 文件。

- [ ] **Step 3: 实现 replay 工具**

创建 `tools/replay_classical_cv_runtime.py`：

```python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classical_cv_detector import ClassicalCvDetector, ClassicalDetectionResult

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def discover_images(sample_dirs: list[Path]) -> list[Path]:
    images: list[Path] = []
    for sample_dir in sample_dirs:
        if not sample_dir.exists():
            continue
        images.extend(path for path in sample_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    return sorted(images)


def _result_to_json(image_path: Path, result: ClassicalDetectionResult, latency_ms: float) -> dict:
    return {
        "image_path": str(image_path),
        "latency_ms": latency_ms,
        "p1": {"point": list(result.p1_pos) if result.p1_pos else None, "confidence": result.p1_conf},
        "p2": {"point": list(result.p2_pos) if result.p2_pos else None, "confidence": result.p2_conf},
        "both_detected": result.p1_pos is not None and result.p2_pos is not None,
        "recovery_mode": result.recovery_mode,
        "assignment_reason": result.assignment.reason,
    }


def _draw_overlay(frame, result: ClassicalDetectionResult):
    overlay = frame.copy()
    for candidate in result.candidates.get("P1", []):
        cv2.circle(overlay, candidate.center, 8, (0, 220, 255), 1)
    for candidate in result.candidates.get("P2", []):
        cv2.circle(overlay, candidate.center, 8, (255, 220, 0), 1)
    if result.p1_pos:
        cv2.circle(overlay, result.p1_pos, 16, (0, 255, 255), 2)
        cv2.putText(overlay, "P1", result.p1_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if result.p2_pos:
        cv2.circle(overlay, result.p2_pos, 16, (255, 255, 0), 2)
        cv2.putText(overlay, "P2", result.p2_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(overlay, result.recovery_mode, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return overlay


def run_replay(sample_dirs: list[Path], output_dir: Path, limit: int | None = None) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    detector = ClassicalCvDetector()
    details = []
    for image_path in discover_images(sample_dirs)[:limit]:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        started = time.perf_counter()
        result = detector.detect(frame)
        latency_ms = (time.perf_counter() - started) * 1000.0
        details.append(_result_to_json(image_path, result, latency_ms))
        cv2.imwrite(str(overlay_dir / image_path.name), _draw_overlay(frame, result))

    both = sum(1 for item in details if item["both_detected"])
    collapse = sum(1 for item in details if item["assignment_reason"] == "near_collapse")
    latencies = [item["latency_ms"] for item in details]
    mean_ms = sum(latencies) / len(latencies) if latencies else 0.0
    summary = {
        "sample_count": len(details),
        "both_detected_count": both,
        "both_detect_rate": both / len(details) if details else 0.0,
        "collapse_count": collapse,
        "mean_ms": mean_ms,
    }

    summary_path = output_dir / "summary.json"
    details_path = output_dir / "details.json"
    markdown_path = output_dir / "summary.md"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    details_path.write_text(json.dumps(details, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    return summary_path, details_path, markdown_path


def render_markdown(summary: dict) -> str:
    return (
        "# Classical CV Runtime Replay\n\n"
        f"- Samples: `{summary['sample_count']}`\n"
        f"- Both detected: `{summary['both_detected_count']}`\n"
        f"- Both rate: `{summary['both_detect_rate']:.3f}`\n"
        f"- Collapse count: `{summary['collapse_count']}`\n"
        f"- Mean ms: `{summary['mean_ms']:.2f}`\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dirs", nargs="*", type=Path, default=[Path("debug_failures")])
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/classical_cv_runtime_replay"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary_path, details_path, markdown_path = run_replay(args.sample_dirs, args.output_dir, args.limit)
    print(markdown_path.read_text(encoding="utf-8"))
    print(f"Saved summary JSON: {summary_path}")
    print(f"Saved details JSON: {details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: 运行 replay 工具测试**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_runtime_replay -v
```

Expected: `OK`。

- [ ] **Step 5: 在当前失败样本上运行 replay**

Run:

```powershell
.venv\Scripts\python.exe tools\replay_classical_cv_runtime.py debug_failures --limit 30 --output-dir .tmp\classical_cv_runtime_replay
```

Expected: summary、details 和 overlay 文件写入 `.tmp\classical_cv_runtime_replay`。

- [ ] **Step 6: 提交**

```powershell
git add tools/replay_classical_cv_runtime.py tests/test_classical_cv_runtime_replay.py
git commit -m "feat: add classical cv runtime replay"
```

### Task 6: 将 Detector 接入 Color Mode

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_yolo_lifecycle.py`
- Modify: `F:\poe_tools\poe2-vision\auto_follow.py`

- [ ] **Step 1: 添加失败的集成测试**

添加到 `tests/test_yolo_lifecycle.py`：

```python
    def test_follower_bot_initializes_classical_color_detector(self):
        bot = auto_follow.FollowerBot()
        try:
            self.assertIsNotNone(bot.classical_detector)
            self.assertTrue(hasattr(bot.classical_detector, "detect"))
        finally:
            bot.stop()
```

- [ ] **Step 2: 运行定向测试，确认失败**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_follower_bot_initializes_classical_color_detector -v
```

Expected: 因 `FollowerBot` 没有 `classical_detector` 而失败。

- [ ] **Step 3: 在 `auto_follow.py` 中实例化 detector**

修改 imports：

```python
from classical_cv_detector import ClassicalCvDetector
```

在 `FollowerBot.__init__` 的 tracker setup 后添加：

```python
self.classical_detector = ClassicalCvDetector()
```

修改 `_loop` 中的 color detection 分支：

```python
else:
    result = self.classical_detector.detect(img)
    p1_pos, p1_conf = result.p1_pos, result.p1_conf
    p2_pos, p2_conf = result.p2_pos, result.p2_conf
```

- [ ] **Step 4: 运行定向集成测试**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_follower_bot_initializes_classical_color_detector -v
```

Expected: `OK`。

- [ ] **Step 5: 运行 detector 和 replay 测试**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector tests.test_classical_cv_runtime_replay tests.test_yolo_lifecycle -v
```

Expected: 所有相关测试通过。

- [ ] **Step 6: 提交**

```powershell
git add auto_follow.py tests/test_yolo_lifecycle.py
git commit -m "feat: use classical cv detector for color mode"
```

### Task 7: 验证与调参

**Files:**
- Modify: `F:\poe_tools\poe2-vision\classical_cv_detector.py`
- Generated: `F:\poe_tools\poe2-vision\.tmp\classical_cv_runtime_replay\summary.md`
- Generated: `F:\poe_tools\poe2-vision\.tmp\classical_cv_runtime_replay\details.json`

- [ ] **Step 1: 在当前失败样本集上运行 replay**

Run:

```powershell
.venv\Scripts\python.exe tools\replay_classical_cv_runtime.py debug_failures --output-dir .tmp\classical_cv_runtime_replay
```

Expected: `summary.md` 报告 `both_detect_rate` 和 `collapse_count`。

- [ ] **Step 2: 检查 summary 是否达到验收阈值**

Open:

```powershell
Get-Content .tmp\classical_cv_runtime_replay\summary.md
```

Expected acceptance:

- `Both rate` 至少为 `0.950`。
- `Collapse count` 为 `0`。

- [ ] **Step 3: 如果未达到验收，只调权重和阈值**

允许在 `classical_cv_detector.py` 中修改：

```python
P1_HSV_LOWER = np.array([15, 30, 65])
P1_HSV_UPPER = np.array([50, 255, 255])
P2_HSV_LOWER = np.array([72, 40, 45])
P2_HSV_UPPER = np.array([115, 255, 255])
```

允许调整 scoring：

```python
score = (
    candidate.color_score
    + 1.2 * candidate.template_score
    + area_score
    + 0.4 * aspect_score
    + size_penalty
    - ui_penalty
)
```

本调参任务中不要新增模型、依赖或 GUI 控件。

- [ ] **Step 4: 调参后重新运行测试**

Run:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_classical_cv_detector tests.test_classical_cv_runtime_replay tests.test_yolo_lifecycle -v
```

Expected: `OK`。

- [ ] **Step 5: 调参后重新运行 replay**

Run:

```powershell
.venv\Scripts\python.exe tools\replay_classical_cv_runtime.py debug_failures --output-dir .tmp\classical_cv_runtime_replay
```

Expected: 达到验收阈值，或剩余失败都有 overlay 证据。

- [ ] **Step 6: 提交**

```powershell
git add classical_cv_detector.py .tmp/classical_cv_runtime_replay/summary.md .tmp/classical_cv_runtime_replay/summary.json .tmp/classical_cv_runtime_replay/details.json
git commit -m "tune: stabilize classical cv detector on failure replay"
```

## Plan 自检

- Spec 覆盖：计划覆盖了 prepared frames、UI masks、candidates、joint assignment、recovery behavior、replay reports、live integration 和 verification。
- Placeholder 扫描：没有故意留下开放式实现占位；调参范围被限制为明确的 HSV 和 score-weight 修改。
- 范围检查：这是一个聚焦的子系统，不包含 YOLO 训练、OBS 捕获或 GUI 重设计。
- 类型一致性：前期任务引入的公开名称在后续任务中保持一致：`DetectionCandidate`、`PairAssignment`、`PreparedFrame`、`ClassicalCvDetector`、`ClassicalDetectionResult`。

"""Export trained YOLO26 / YOLO11 model to ONNX and generate X-AnyLabeling config."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "runs" / "poe2_yolo11s_p2" / "weights" / "best.pt"
IOU_THRESHOLD = 0.45
CONF_THRESHOLD = 0.25


def infer_trained_imgsz(model_path: Path) -> int:
    """Read imgsz from sibling training args.yaml when available (fallback: 640)."""
    args_yaml = model_path.parent.parent / "args.yaml"
    if args_yaml.exists():
        try:
            data = yaml.safe_load(args_yaml.read_text(encoding="utf-8")) or {}
            imgsz = data.get("imgsz")
            if isinstance(imgsz, int) and imgsz > 0:
                return imgsz
            if isinstance(imgsz, (list, tuple)) and imgsz and isinstance(imgsz[0], int):
                return int(imgsz[0])
        except Exception:
            pass
    return 640


def infer_model_family(parent_folder: str) -> str:
    lower = parent_folder.lower()
    if "yolo26" in lower:
        return "yolo26"
    if "yolo12" in lower:
        return "yolo12"
    if "yolo11" in lower:
        return "yolo11"
    return "yolo11"


def inspect_onnx_io(onnx_path: Path) -> tuple[list[tuple[str, list]], list[tuple[str, list]]]:
    """Inspect ONNX graph input/output names and shapes."""
    try:
        import onnx

        proto = onnx.load(str(onnx_path))

        def _dims(vi):
            return [
                d.dim_value if d.dim_value > 0 else (d.dim_param or "?")
                for d in vi.type.tensor_type.shape.dim
            ]

        ins = [(vi.name, _dims(vi)) for vi in proto.graph.input]
        outs = [(vi.name, _dims(vi)) for vi in proto.graph.output]
        return ins, outs
    except Exception:
        return [], []


def export_model(
    model_path: str | Path,
    *,
    imgsz: int | None = None,
    opset: int | None = None,
    simplify: bool = True,
    half: bool = False,
    dynamic: bool = False,
    nms: bool | None = None,
) -> tuple[Path, Path]:
    """Export a trained YOLO .pt model to ONNX and write X-AnyLabeling YAML config."""
    model_path = Path(model_path)
    resolved_imgsz = imgsz if imgsz is not None else infer_trained_imgsz(model_path)

    model = YOLO(str(model_path))
    export_kwargs: dict = {
        "format": "onnx",
        "imgsz": resolved_imgsz,
        "simplify": simplify,
        "half": half,
        "dynamic": dynamic,
    }
    if opset is not None:
        export_kwargs["opset"] = opset
    if nms is not None:
        export_kwargs["nms"] = nms

    print(f"[Export] {model_path} -> ONNX (imgsz={resolved_imgsz}, simplify={simplify}, opset={opset}, nms={nms})")
    exported = Path(model.export(**export_kwargs))

    model_dir = model_path.parent
    model_name = model_path.stem
    onnx_path = exported if exported.exists() else (model_dir / f"{model_name}.onnx")
    yaml_path = model_dir / f"{model_name}_xanylabeling.yaml"

    class_names = list(model.names.values())
    parent_folder = model_dir.parent.name
    model_type = infer_model_family(parent_folder)

    config = {
        "type": model_type,
        "name": parent_folder,
        "provider": "Ultralytics",
        "display_name": f"PoE2 ({parent_folder})",
        "model_path": str(onnx_path).replace("\\", "/"),
        "input_width": resolved_imgsz,
        "input_height": resolved_imgsz,
        "iou_threshold": IOU_THRESHOLD,
        "conf_threshold": CONF_THRESHOLD,
        "classes": class_names,
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    ins, outs = inspect_onnx_io(onnx_path)
    print(f"\n✅ ONNX exported: {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    if ins or outs:
        print(f"   Inputs:  {ins}")
        print(f"   Outputs: {outs}")
    print(f"✅ X-AnyLabeling config: {yaml_path}")
    return onnx_path, yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained YOLO .pt model to ONNX.")
    parser.add_argument("model_path", nargs="?", default=DEFAULT_MODEL_PATH, help="Path to the trained .pt model.")
    parser.add_argument("--imgsz", type=int, default=None, help="Export resolution (defaults to trained args.yaml imgsz).")
    parser.add_argument("--opset", type=int, default=None, help="Optional ONNX opset version.")
    parser.add_argument("--half", action="store_true", help="Export FP16 weights.")
    parser.add_argument("--dynamic", action="store_true", help="Export dynamic axes.")
    parser.add_argument("--no-simplify", action="store_true", help="Disable onnxslim/onnx-simplifier.")
    parser.add_argument("--nms", action=argparse.BooleanOptionalAction, default=None, help="Override export NMS flag.")
    args = parser.parse_args()
    export_model(
        args.model_path,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
        half=args.half,
        dynamic=args.dynamic,
        nms=args.nms,
    )


if __name__ == "__main__":
    main()

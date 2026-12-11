"""Train YOLO26 / YOLO11 P1/P2 detector with small-object optimizations.

Examples:
    # Train YOLO26s @ 960 on cleaned full-res dataset and auto-export ONNX
    python training/train_yolo.py --family yolo26 --size s --imgsz 960 --epochs 200 --export-onnx

    # Train YOLO26s-P2 @ 960 with pretrained backbone transfer from yolo26s.pt
    python training/train_yolo.py --family yolo26 --size s --p2 --imgsz 960 --epochs 200 --export-onnx

    # Interactive mode (when run without CLI flags)
    python training/train_yolo.py
"""
from __future__ import annotations

import argparse
from multiprocessing import freeze_support
import os
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
MODELS_DIR = REPO_ROOT / "models"
DEFAULT_DATA_YAML = REPO_ROOT / "yolo_dataset" / "poe2_cleaned_v2" / "data.yaml"
FALLBACK_DATA_YAML = REPO_ROOT / "yolo_dataset" / "POE2.v5i.yolov11" / "data.yaml"


def resolve_default_data() -> Path:
    return DEFAULT_DATA_YAML if DEFAULT_DATA_YAML.exists() else FALLBACK_DATA_YAML


def resolve_pretrained_weights(family: str, size: str) -> str:
    """Prefer cached weights in models/ to avoid cluttering repo root."""
    filename = f"{family}{size}.pt"
    local_path = MODELS_DIR / filename
    if local_path.exists():
        return str(local_path)
    return filename


def resolve_model_spec(family: str, size: str, use_p2: bool, no_pretrained: bool, pretrained_override: str | None) -> tuple[str, str | None]:
    """Return `(model_target, pretrained_arg)` for Ultralytics YOLO."""
    if use_p2:
        if family == "yolo11":
            cfg = CONFIG_DIR / f"yolo11{size}-p2.yaml"
            model_target = str(cfg) if cfg.exists() else f"yolo11{size}-p2.yaml"
        else:
            # Ultralytics 8.4+ ships yolo26-p2.yaml and resolves yolo26{size}-p2.yaml natively
            model_target = f"{family}{size}-p2.yaml"
        if no_pretrained:
            return model_target, None
        return model_target, pretrained_override or resolve_pretrained_weights(family, size)

    if no_pretrained:
        return f"{family}{size}.yaml", None
    return pretrained_override or resolve_pretrained_weights(family, size), None


def recommend_batch_size(size: str, use_p2: bool, imgsz: int) -> int:
    """Pick conservative VRAM-safe defaults for 12-16 GB consumer GPUs."""
    base = {"n": 32, "s": 16, "m": 12, "l": 8, "x": 6}.get(size, 16)
    if use_p2:
        base = max(4, base // 2)
    if imgsz >= 1280:
        base = max(4, base // 2)
    elif imgsz >= 960 and size in ("m", "l", "x"):
        base = max(4, (base * 2) // 3)
    return base


def default_run_name(family: str, size: str, use_p2: bool, imgsz: int) -> str:
    p2_tag = "_p2" if use_p2 else ""
    img_tag = f"_{imgsz}" if imgsz != 640 else ""
    return f"poe2_{family}{size}{p2_tag}{img_tag}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLO26 / YOLO11 P1/P2 detector.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive prompt mode.")
    parser.add_argument("--family", choices=("yolo26", "yolo11"), default="yolo26")
    parser.add_argument("--size", choices=("n", "s", "m", "l", "x"), default="s")
    parser.add_argument("--p2", action="store_true", help="Enable P2/4 high-resolution head for tiny markers.")
    parser.add_argument("--imgsz", type=int, default=960, help="Training image size (e.g. 640, 960, 1280).")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--batch", type=int, default=None, help="Batch size (-1 for Ultralytics auto-batch).")
    parser.add_argument(
        "--workers",
        type=int,
        default=0 if sys.platform == "win32" else 4,
        help="Dataloader workers (default 0 on Windows to avoid spawn deadlocks).",
    )
    parser.add_argument(
        "--cache",
        choices=("ram", "disk", "none"),
        default="ram",
        help="Dataset caching mode (default: ram, ~600MB for 210x960px frames, avoids repeated PNG decoding).",
    )
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases online logging.")
    parser.add_argument("--data", type=Path, default=resolve_default_data())
    parser.add_argument("--name", type=str, default=None, help="Run directory name under runs/.")
    parser.add_argument("--pretrained", type=str, default=None, help="Override pretrained .pt checkpoint path.")
    parser.add_argument("--no-pretrained", action="store_true", help="Train from scratch without pretrained weights.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume an interrupted run from last.pt.")
    parser.add_argument("--fine-tune", type=Path, default=None, help="Fine-tune starting from an existing best.pt.")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--small-obj-aug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply PoE2 tiny overhead-tag augmentations (fliplr=0, erasing=0, gentler scale, cos_lr).",
    )
    parser.add_argument("--close-mosaic", type=int, default=20)
    parser.add_argument("--rect", action="store_true", help="Use rectangular training batches.")
    parser.add_argument("--export-onnx", action="store_true", help="Export best.pt to ONNX after training.")
    return parser


def interactive_args() -> argparse.Namespace:
    print("\n选择模型系列:")
    print("  1. YOLO26 (推荐，2026 新一代：STAL 小目标分配 + 去 DFL + 原生端到端)")
    print("  2. YOLO11 (旧基线)")
    fam_in = input("选择系列 [1/2, Default: 1]: ").strip()
    family = "yolo11" if fam_in == "2" else "yolo26"

    print(f"\n选择 {family.upper()} 尺寸:")
    print("  1. Nano (n)   - 最快")
    print("  2. Small (s)  - 均衡 (默认)")
    print("  3. Medium (m) - 更高精度")
    print("  4. Large (l)  - 较慢")
    print("  5. Extra (x)  - 最慢")
    size_map = {"1": "n", "n": "n", "2": "s", "s": "s", "3": "m", "m": "m", "4": "l", "l": "l", "5": "x", "x": "x"}
    size = size_map.get(input("选择尺寸 [1-5/n/s/m/l/x, Default: s]: ").strip().lower(), "s")

    use_p2 = input("是否启用 P2/4 小目标检测头? [y/N, Default: N]: ").strip().lower() == "y"
    imgsz_in = input("输入分辨率 imgsz (推荐 960 或 1280，旧基线 640) [Default: 960]: ").strip()
    imgsz = int(imgsz_in) if imgsz_in.isdigit() else 960

    rec_batch = recommend_batch_size(size, use_p2, imgsz)
    batch_in = input(f"Batch Size [Default: {rec_batch}, auto=-1]: ").strip().lower()
    if batch_in == "auto":
        batch = -1
    elif batch_in.isdigit():
        batch = int(batch_in)
    else:
        batch = rec_batch

    epochs_in = input("训练轮数 [Default: 200]: ").strip()
    epochs = int(epochs_in) if epochs_in.isdigit() else 200

    default_data = resolve_default_data()
    data_in = input(f"数据集 data.yaml [Default: {default_data.relative_to(REPO_ROOT)}]: ").strip()
    data_path = Path(data_in) if data_in else default_data
    if not data_path.is_absolute():
        data_path = REPO_ROOT / data_path

    name = default_run_name(family, size, use_p2, imgsz)
    resume_path = None
    fine_tune_path = None
    last_ckpt = REPO_ROOT / "runs" / name / "weights" / "last.pt"
    best_ckpt = REPO_ROOT / "runs" / name / "weights" / "best.pt"
    if last_ckpt.exists():
        print(f"\n发现已有训练: {name}")
        print("  r = 继续未完成训练 (Resume)")
        print("  f = 基于 best.pt 微调 (Fine-tune)")
        print("  n = 从头开始 (New)")
        act = input("选择 [r/f/n, Default: n]: ").strip().lower()
        if act == "r":
            resume_path = last_ckpt
        elif act == "f" and best_ckpt.exists():
            fine_tune_path = best_ckpt

    export_onnx = input("训练完成后自动导出 ONNX? [Y/n, Default: Y]: ").strip().lower() != "n"

    return argparse.Namespace(
        interactive=True,
        family=family,
        size=size,
        p2=use_p2,
        imgsz=imgsz,
        epochs=epochs,
        patience=60,
        batch=batch,
        workers=0 if sys.platform == "win32" else 4,
        cache="ram",
        wandb=False,
        data=data_path,
        name=name,
        pretrained=None,
        no_pretrained=False,
        resume=resume_path,
        fine_tune=fine_tune_path,
        device="0" if torch.cuda.is_available() else "cpu",
        seed=42,
        small_obj_aug=True,
        close_mosaic=20,
        rect=False,
        export_onnx=export_onnx,
    )


def run_training(args: argparse.Namespace) -> Path:
    if not getattr(args, "wandb", False):
        os.environ["WANDB_MODE"] = "disabled"

    from ultralytics import YOLO

    print("=" * 60)
    print("CUDA & Ultralytics Environment")
    print("=" * 60)
    import ultralytics

    print(f"PyTorch:     {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"CUDA:        {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA ver:    {torch.version.cuda}")
        print(f"GPU:         {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    if args.resume is not None:
        ckpt = Path(args.resume)
        print(f"\nResuming training from {ckpt}...")
        model = YOLO(str(ckpt))
        model.train(resume=True)
        return ckpt.parent / "best.pt"

    run_name = args.name or default_run_name(args.family, args.size, args.p2, args.imgsz)
    batch_size = args.batch if args.batch is not None else recommend_batch_size(args.size, args.p2, args.imgsz)
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = REPO_ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    if args.fine_tune is not None:
        model_target = str(args.fine_tune)
        pretrained_arg = None
    else:
        model_target, pretrained_arg = resolve_model_spec(
            args.family, args.size, args.p2, args.no_pretrained, args.pretrained
        )

    print(f"\nRun Name:    {run_name}")
    print(f"Model:       {model_target}")
    print(f"Pretrained:  {pretrained_arg if pretrained_arg is not None else ('built-in' if not args.no_pretrained else 'False (scratch)')}")
    print(f"Dataset:     {data_path}")
    print(f"Resolution:  {args.imgsz} | Batch: {batch_size} | Epochs: {args.epochs} | Patience: {args.patience}")
    print(f"SmallObjAug: {args.small_obj_aug} (fliplr=0, erasing=0, scale=0.3, cos_lr=True)")

    cache_arg: str | bool = False if getattr(args, "cache", "ram") == "none" else getattr(args, "cache", "ram")
    model = YOLO(model_target)
    train_args: dict = {
        "data": str(data_path),
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": batch_size,
        "workers": args.workers,
        "cache": cache_arg,
        "device": args.device,
        "project": str(REPO_ROOT / "runs"),
        "name": run_name,
        "exist_ok": True,
        "seed": args.seed,
        "rect": args.rect,
        "plots": True,
    }

    if pretrained_arg is not None:
        train_args["pretrained"] = pretrained_arg
    elif args.no_pretrained:
        train_args["pretrained"] = False

    if args.small_obj_aug:
        # PoE2 P1/P2 are tiny (~20px) asymmetric text overhead tags:
        # - Never horizontally flip text glyphs ("P1"/"P2")
        # - Disable random erasing so tiny tags are not wiped out
        # - Keep gentler scale range so tags stay legible
        train_args.update(
            {
                "fliplr": 0.0,
                "flipud": 0.0,
                "erasing": 0.0,
                "scale": 0.3,
                "hsv_h": 0.015,
                "hsv_s": 0.5,
                "hsv_v": 0.4,
                "close_mosaic": args.close_mosaic,
                "cos_lr": True,
            }
        )

    model.train(**train_args)

    best_pt = REPO_ROOT / "runs" / run_name / "weights" / "best.pt"
    if args.export_onnx and best_pt.exists():
        from training.export import export_model

        export_model(best_pt, imgsz=args.imgsz)
    return best_pt


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        args = interactive_args()
    else:
        args = build_parser().parse_args(argv)
        if args.interactive:
            args = interactive_args()
    run_training(args)


if __name__ == "__main__":
    freeze_support()
    main()

"""Check CUDA availability and start GPU training."""
import torch
from multiprocessing import freeze_support
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / "configs"

def main():
    print("="*50)
    print("CUDA Check")
    print("="*50)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU count: {torch.cuda.device_count()}")
    else:
        print("WARNING: CUDA not available, will use CPU")
    print("="*50)

    print("\nSelect YOLOv11 Model Size:")
    print("1. Nano (n) - Fastest, lowest accuracy")
    print("2. Small (s) - Balanced (Default)")
    print("3. Medium (m) - Slower, higher accuracy")
    print("4. Large (l) - Slow, high accuracy")
    print("5. Extra (x) - Slowest, highest accuracy")
    print("6. P2-Small (p2) - Small + P2 head for tiny objects")
    
    choice = input("Enter 1-6 or n/s/m/l/x/p2 [Default: s]: ").strip().lower()
    
    model_map = {
        '1': 'n', 'n': 'n',
        '2': 's', 's': 's', 
        '3': 'm', 'm': 'm',
        '4': 'l', 'l': 'l',
        '5': 'x', 'x': 'x',
        '6': 'p2', 'p2': 'p2'
    }
    
    size = model_map.get(choice, 's')
    
    # Handle P2 custom model
    if size == 'p2':
        print("\nP2 模型尺寸:")
        print("  n = Nano (最快)")
        print("  s = Small (默认)")
        print("  m = Medium")
        print("  l = Large")
        print("  x = Extra (最慢但最准)")
        p2_size = input("选择 P2 模型尺寸 [Default: s]: ").strip().lower()
        if p2_size not in ['n', 's', 'm', 'l', 'x']:
            p2_size = 's'
        model_name = str(CONFIG_DIR / f"yolo11{p2_size}-p2.yaml")  # Size-specific P2 config
        project_name = f"poe2_yolo11{p2_size}_p2"
        pretrain_weights = None  # yaml already has correct channels
        print(f"\n将使用 {model_name} 配置 (已内置 {p2_size} 尺寸的通道数)...")
    else:
        model_name = f"yolo11{size}.pt"
        project_name = f"poe2_yolo11{size}"
        pretrain_weights = None
    
    # Batch size selection (model-aware defaults)
    default_batch = {'n': 32, 's': 16, 'm': 16, 'l': 8, 'x': 8, 'p2': 8}.get(size, 16)
    print(f"\nBatch Size (larger = faster but more VRAM):")
    print(f"  Recommended for {model_name}: {default_batch}")
    print("  Enter 'auto' for automatic detection (may cause OOM on large models)")
    batch_input = input(f"Enter batch size [Default: {default_batch}]: ").strip().lower()
    
    if batch_input == 'auto':
        batch_size = -1  # Ultralytics auto-batch
    elif batch_input.isdigit():
        batch_size = int(batch_input)
    else:
        batch_size = default_batch
    
    # Resume or fine-tune from existing checkpoint
    last_checkpoint = REPO_ROOT / "runs" / project_name / "weights" / "last.pt"
    best_checkpoint = REPO_ROOT / "runs" / project_name / "weights" / "best.pt"
    use_checkpoint = None
    if last_checkpoint.exists():
        print(f"\n发现已有训练: {project_name}")
        print("  r = 继续未完成的训练 (Resume)")
        print("  f = 基于 best.pt 微调 (Fine-tune, 新增 epochs)")
        print("  n = 从头开始 (New training)")
        choice = input("选择 [r/f/n, Default: n]: ").strip().lower()
        
        if choice == 'r':
            print(f"\n继续训练 from {last_checkpoint}...")
            from ultralytics import YOLO
            model = YOLO(last_checkpoint)
            try:
                model.train(resume=True)
                return
            except AssertionError as e:
                print(f"\n⚠️ 无法继续: {e}")
                print("训练已完成，请选择 'f' 进行微调或 'n' 从头开始")
                return
        elif choice == 'f':
            use_checkpoint = best_checkpoint
            print(f"\n将基于 {best_checkpoint} 进行微调...")
    
    # Epochs selection
    epochs_input = input("\n训练轮数 [Default: 100]: ").strip()
    epochs = int(epochs_input) if epochs_input.isdigit() else 100
    
    # Determine which model to use
    if use_checkpoint and Path(use_checkpoint).exists():
        model_to_use = use_checkpoint
        print(f"\n微调模式: {model_to_use} | batch={batch_size} | epochs={epochs}")
    else:
        model_to_use = model_name
        print(f"\n新训练: {model_to_use} | batch={batch_size} | epochs={epochs}")
    
    print(f"Output will be saved to: runs/{project_name}")

    # Start training with GPU
    from ultralytics import YOLO

    model = YOLO(model_to_use)
    
    # Build training arguments
    train_args = {
        'data': str(REPO_ROOT / 'yolo_dataset' / 'POE2.v5i.yolov11' / 'data.yaml'),
        'epochs': epochs,
        'imgsz': 640,
        'batch': batch_size,
        'device': 0 if torch.cuda.is_available() else 'cpu',
        'project': str(REPO_ROOT / 'runs'),
        'name': project_name,
        'exist_ok': True
    }
    
    # If using P2 yaml config with pretrained weights, pass pretrained arg
    if pretrain_weights and model_to_use.endswith('.yaml'):
        train_args['pretrained'] = pretrain_weights
        print(f"使用预训练权重: {pretrain_weights}")
    
    model.train(**train_args)

if __name__ == '__main__':
    freeze_support()
    main()


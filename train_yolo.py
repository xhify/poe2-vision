"""Check CUDA availability and start GPU training."""
import torch
from multiprocessing import freeze_support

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

    # Select Model Size
    print("\nSelect YOLOv11 Model Size:")
    print("1. Nano (n) - Fastest, lowest accuracy")
    print("2. Small (s) - Balanced (Default)")
    print("3. Medium (m) - Slower, higher accuracy")
    print("4. Large (l) - Slow, high accuracy")
    
    choice = input("Enter 1-4 or n/s/m/l [Default: s]: ").strip().lower()
    
    model_map = {
        '1': 'n', 'n': 'n',
        '2': 's', 's': 's', 
        '3': 'm', 'm': 'm',
        '4': 'l', 'l': 'l'
    }
    
    size = model_map.get(choice, 's')
    model_name = f"yolo11{size}.pt"
    project_name = f"poe2_yolo11{size}"
    
    print(f"\nTraining {model_name}...")
    print(f"Output will be saved to: runs/{project_name}")

    # Start training with GPU
    from ultralytics import YOLO

    model = YOLO(model_name)
    model.train(
        data='yolo_dataset/data.yaml',
        epochs=200,
        imgsz=640,
        device=0 if torch.cuda.is_available() else 'cpu',
        project='runs',
        name=project_name,
        exist_ok=True # Verify overwrite if same name
    )

if __name__ == '__main__':
    freeze_support()
    main()


"""Export YOLO model to ONNX and generate XAnyLabeling config."""
import argparse
from pathlib import Path

from ultralytics import YOLO
import yaml

# Configuration
REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "runs" / "poe2_yolo11s_p2" / "weights" / "best.pt"
IOU_THRESHOLD = 0.45
CONF_THRESHOLD = 0.25

def export_model(model_path):
    """Export model to ONNX and generate XAnyLabeling YAML config."""
    model_path = Path(model_path)
    
    # Load and export model
    model = YOLO(str(model_path))
    model.export(format="onnx", imgsz=640)
    
    # Get paths
    model_dir = model_path.parent
    model_name = model_path.stem
    onnx_path = model_dir / f"{model_name}.onnx"
    yaml_path = model_dir / f"{model_name}_xanylabeling.yaml"
    
    # Get class names from model
    class_names = list(model.names.values())
    
    # Get model type from parent folder name
    parent_folder = model_dir.parent.name
    
    # Generate XAnyLabeling config
    config = {
        'type': 'yolo11',
        'name': parent_folder,
        'provider': 'Ultralytics',
        'display_name': f"PoE2 ({parent_folder})",
        'model_path': str(onnx_path).replace('\\', '/'),
        'iou_threshold': IOU_THRESHOLD,
        'conf_threshold': CONF_THRESHOLD,
        'classes': class_names
    }
    
    # Save YAML
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"\n✅ ONNX exported: {onnx_path}")
    print(f"✅ XAnyLabeling config: {yaml_path}")
    print(f"\n📋 Config content:")
    print("-" * 40)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("-" * 40)
    
    return onnx_path, yaml_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a trained YOLO .pt model to ONNX.")
    parser.add_argument("model_path", nargs="?", default=MODEL_PATH, help="Path to the trained .pt model.")
    args = parser.parse_args()
    export_model(args.model_path)

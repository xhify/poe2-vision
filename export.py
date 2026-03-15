"""Export YOLO model to ONNX and generate XAnyLabeling config."""
from ultralytics import YOLO
import os
import yaml

# Configuration
MODEL_PATH = r"F:\poe_tools\poe2-vision\runs\poe2_yolo11s_p2\weights\best.pt"
IOU_THRESHOLD = 0.45
CONF_THRESHOLD = 0.25

def export_model(model_path):
    """Export model to ONNX and generate XAnyLabeling YAML config."""
    
    # Load and export model
    model = YOLO(model_path)
    model.export(format="onnx", imgsz=640)
    
    # Get paths
    model_dir = os.path.dirname(model_path)
    model_name = os.path.basename(model_path).replace('.pt', '')
    onnx_path = os.path.join(model_dir, f"{model_name}.onnx")
    yaml_path = os.path.join(model_dir, f"{model_name}_xanylabeling.yaml")
    
    # Get class names from model
    class_names = list(model.names.values())
    
    # Get model type from parent folder name
    parent_folder = os.path.basename(os.path.dirname(model_dir))
    
    # Generate XAnyLabeling config
    config = {
        'type': 'yolo11',
        'name': parent_folder,
        'provider': 'Ultralytics',
        'display_name': f"PoE2 ({parent_folder})",
        'model_path': onnx_path.replace('\\', '/'),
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
    export_model(MODEL_PATH)
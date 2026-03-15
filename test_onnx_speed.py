"""
PyTorch vs ONNX 速度对比测试脚本
使用 ultralytics 内置的 ONNX 推理功能
"""
import time
import numpy as np
from ultralytics import YOLO

# 模型路径
MODEL_PT = "runs/poe2_yolo11s_p2/weights/best.pt"
MODEL_ONNX = "runs/poe2_yolo11s_p2/weights/best.onnx"

def test_model(model_path, name, iterations=100):
    print(f"\n[{name}] 加载模型: {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"加载失败: {e}")
        return None

    img = np.random.randint(0, 255, (1200, 1920, 3), dtype=np.uint8)
    
    print(f"[{name}] 预热...")
    for _ in range(10):
        model(img, verbose=False, imgsz=640)
        
    print(f"[{name}] 开始测试 ({iterations}次)...")
    times = []
    for _ in range(iterations):
        t0 = time.time()
        model(img, verbose=False, imgsz=640)
        times.append((time.time() - t0) * 1000)
        
    avg = np.mean(times)
    print(f"  平均: {avg:.2f}ms | 最小: {np.min(times):.2f}ms | 最大: {np.max(times):.2f}ms | FPS: {1000/avg:.1f}")
    return avg

def main():
    print("=" * 60)
    print("PyTorch (.pt) vs ONNX (.onnx) 速度对比")
    print("使用 ultralytics 内置推理")
    print("=" * 60)
    
    t_pt = test_model(MODEL_PT, "PyTorch")
    t_onnx = test_model(MODEL_ONNX, "ONNX")
    
    print("\n" + "=" * 60)
    print("结论")
    print("=" * 60)
    if t_pt and t_onnx:
        winner = "ONNX" if t_onnx < t_pt else "PyTorch"
        print(f"胜出: {winner}")
        print(f"PyTorch: {t_pt:.2f}ms")
        print(f"ONNX:    {t_onnx:.2f}ms")
        diff = abs(t_pt - t_onnx) / max(t_pt, t_onnx) * 100
        print(f"差异:    {diff:.1f}%")

if __name__ == "__main__":
    main()

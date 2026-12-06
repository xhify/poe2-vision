# PoE 2 Auto-Follow Assistant

一个用于 Path of Exile 2 的自动跟随辅助工具，通过屏幕识别自动控制 P2 角色跟随 P1。

## ✨ 功能特性

### 核心功能
- **自动跟随**: 识别 P1/P2 玩家位置，自动控制 P2 移动
- **双检测模式**: 支持 **颜色检测** 和 **YOLO 深度学习** 两种检测方式
- **物理手柄穿透**: 读取真实手柄输入，实现按钮一对一映射（包括 Start/Select）
- **手动覆盖**: 推动摇杆即可临时接管控制，带有冷却时间平滑过渡

### GUI 界面
- **两栏布局**: 左侧设置面板，右侧可视化与日志
- **实时检测预览**: 显示缩略画面、P1/P2 检测框和方向向量
- **运行日志面板**: 替代终端输出，显示检测性能和状态信息
- **可视化 Overlay**: 在游戏上层显示检测状态（可选）

### 性能优化
- **GPU 加速**: 支持 CUDA 加速的 YOLO 推理
- **多线程截图**: 独立截图线程，减少主循环阻塞
- **日志限流**: 避免高频输出拖慢性能

## 🛠️ 安装

### 环境要求
- Windows 10/11
- Python 3.10+ (推荐 3.11)
- NVIDIA GPU (YOLO 模式需要)

### 安装步骤

```bash
# 1. 克隆仓库
git clone <repo-url>
cd poe2-vision

# 2. 创建 conda 环境
conda env create -f environment.yml

# 3. 激活环境 (方法一：需要先初始化 shell)
conda init powershell  # 首次使用，之后重启终端
conda activate poe2-vision

# 3. 激活环境 (方法二：使用 conda run，无需 init)
conda run -n poe2-vision python main.py

# 4. 安装虚拟手柄驱动
pip install --upgrade vgamepad

# 5. 安装 YOLO 支持 (可选)
pip install ultralytics

# 6. 重启电脑 (确保驱动生效)
```

> [!TIP]
> 如果在 PowerShell 中 `conda activate` 报错，可使用 `conda run -n poe2-vision python <script.py>` 直接运行脚本。

## 🎮 使用方法

### 1. 采集模板（颜色检测模式）
```bash
python tools/pick_coords.py
```
- 在游戏中截取 P1 (黄色) 和 P2 (蓝色) 的标识
- 保存为 `template_p1.png` 和 `template_p2.png`

### 2. 训练 YOLO 模型（可选）
```bash
# 采集训练数据
python training/yolo_data_collector.py

# 标注数据 (使用 Label Studio 或其他工具)

# 训练模型
python training/train_yolo.py
```

### 3. 启动工具
```bash
python main.py
# 或
python gui.py
```

### 4. 评估 P1/P2 识别效果
```bash
# 使用本地 YOLO 格式数据集，测试颜色检测和模板混合检测
python tools/test_p1p2_detection_dataset.py --dataset-root yolo_dataset/POE2.v5i.yolov11 --detectors color hybrid

# 测试 YOLO/ONNX 模型
python tools/test_p1p2_detection_dataset.py --dataset-root yolo_dataset/POE2.v5i.yolov11 --detectors yolo --model-path runs/poe2_yolo11s_p2/weights/best.pt
```

报告会保存到 `docs/reports/p1p2_detection_dataset/`，包含 `summary.md`、`summary.json` 和逐样本 `details.json`。

### 5. 配置选项

| 选项 | 说明 |
|------|------|
| **检测模式** | Color (颜色) 或 YOLO (深度学习) |
| **YOLO 模型** | 选择已训练的模型文件 |
| **跟随距离** | 低于此距离停止移动 |
| **平滑系数** | 摇杆平滑系数 (0.0-1.0) |
| **随机抖动** | 防止移动过于机械 |
| **手柄选择** | 选择要读取的物理手柄 |
| **Overlay** | 启用可视化覆盖层 |

## 📁 核心文件结构

```
poe2-vision/
├── main.py              # 入口点
├── gui.py               # GUI 界面（含可视化和日志面板）
├── auto_follow.py       # 自动跟随核心逻辑
├── color_detector.py    # 颜色+模板混合检测
├── yolo_detector.py     # YOLO 深度学习检测
├── onnx_detector.py     # ONNX Runtime 推理
├── gamepad_reader.py    # 物理手柄读取
├── overlay.py           # 可视化覆盖层
├── settings_manager.py  # 设置持久化
├── tools/               # 采样、调试、报告生成工具
├── tests/               # 测试脚本
├── training/            # YOLO 训练、导出、数据采集
├── training/configs/    # YOLO P2 模型配置
├── template_p1.png      # P1 模板
├── template_p2.png      # P2 模板
├── runs/                # YOLO 训练结果
└── yolo_dataset/        # YOLO 训练数据
```

## ❓ 故障排除

### 检测帧率低 (~20 FPS)
- 正常现象：主要瓶颈在截图和数据传输，非模型推理
- 对于 60Hz 屏幕的跟随任务已足够

### 检测不到 P1/P2
1. **颜色模式**: 确保已采集正确的模板
2. **YOLO 模式**: 确保模型已训练并加载
3. 检查 GUI 右下角的日志面板

### 摇杆无响应
1. 确认在 GUI 中选择了正确的物理手柄
2. 检查游戏中是否已将虚拟手柄设为 P2 控制器
3. 运行 `python tests/test_vgamepad.py` 测试虚拟手柄

### 虚拟手柄断开
- 程序会自动尝试重连
- 如果频繁断开，尝试重启电脑

## 🔧 技术细节

### YOLO 检测过滤
- 自动忽略屏幕顶部 15% 区域的检测（怪物血条区域）
- 选择置信度最高的 P1 和 P2 检测结果

### 手动覆盖机制
- 摇杆幅度超过阈值时触发手动控制
- 释放后有冷却时间，平滑过渡回自动跟随

## ⚠️ 注意事项

- 本工具仅用于辅助双人游戏，不涉及游戏内作弊
- PoE 2 需要设置为**窗口化**或**无边框窗口**模式
- 确保游戏窗口标题包含 "Path of Exile 2"

## 📄 许可证

MIT License

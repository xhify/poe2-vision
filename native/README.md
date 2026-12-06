# PoE 2 自动跟随助手 — Native Rust 版 (`native/`)

基于 **方案一（Rust 原生栈）** 重构的新一代高性能运行时，保留仓库原有 Python 训练与评测生态，将实时捕获、视觉推理、路径规划与手柄控制全部迁移到无 GIL 的原生 Rust 架构。

## 核心技术升级

| 模块 | 原 Python 实现 | Native Rust 替代方案 |
|---|---|---|
| **屏幕捕获** | `mss` / `dxcam`（屏幕级拷贝、硬编码标题栏偏移） | **WGC (`windows-capture`)** 窗口级硬件捕获 + Win32 `GetClientRect` 精准客户区对齐 |
| **视觉定位** | HSV 颜色过滤 + 模板匹配 / PyTorch YOLO | **`ort` ONNX Runtime (DirectML / CUDA / CPU)** + **可插拔 `Detector` Trait**（内置 YOLO11-P2 解析与 2 通道关键点热力图 `HeatmapOnnxDetector` 支持） |
| **帧间跟踪** | 4/5 帧纯卡尔曼盲猜 | **动态外观块 ZNCC 帧间跟踪器**（ONNX 锚定后自动截取目标特征块，中间帧局部 ROI 亚毫秒级跟踪，丢失立即触发 ONNX 重检） |
| **滤波预测** | 固定步长 `dt=1` 卡尔曼 | **真实时间步长 `dt` 4D 卡尔曼滤波**（带跳变双帧确认与速度限幅） |
| **跟随导航** | `P2 -> P1` 直线向量（易卡墙角/门框） | **光流视觉里程计 + P1 面包屑路径 + Pure Pursuit 纯追踪 + 卡地形自动侧向脱困** |
| **控制线程** | 与视觉检测串行（检测卡顿拖慢按键与接管） | **完全解耦的 250Hz (4ms) 独立控制线程**（原生 `XInputGetState` + 纯 Rust `vigem-client` + 真实 `dt` 手动接管平滑交接） |
| **双输入防冲突** | 手动规避控制器槽位 | 内置 **HidHide 驱动/白名单/隐藏状态检测与一键注册引导** |
| **界面与覆盖层** | CustomTkinter + Tkinter 透明窗（闪烁、低帧率） | **`egui` (`eframe`) GPU 纹理实时预览 + 原生透明置顶鼠标穿透硬件加速 Overlay** |

## 构建与运行

```powershell
# 1. 首次构建前下载官方 Microsoft.ML.OnnxRuntime.DirectML 运行时 DLL（约 16MB，已下载可跳过）
.\native\scripts\fetch_ort_directml.ps1

# 2. 在仓库根目录运行（默认启用 DirectML，兼容 NVIDIA / AMD / Intel 显卡，无需配置 CUDA DLL）
cargo run --release --manifest-path native/Cargo.toml

# 如本机已配置 CUDA 12 + cuDNN 9，可启用 CUDA 后端编译
cargo build --release --manifest-path native/Cargo.toml --no-default-features --features cuda

# 运行全部单元测试 + 真实 best.onnx 数据集集成测试
cargo test --release --manifest-path native/Cargo.toml -- --nocapture
```

构建产物位于 `native/target/release/poe2-follower.exe`（`build.rs` 会自动把 `native/runtime/*.dll` 复制到同目录）。

## 接入未来 2 通道关键点热力图模型

无需改代码：只需在界面中选择输出维度为 `[1, 2, H, W]`（通道 0 = P1 热力图，通道 1 = P2 热力图）的 `.onnx` 模型，`ModelKind::Auto` 会自动切换到 [HeatmapOnnxDetector](file:///f:/poe_tools/poe2-vision/native/src/vision/heatmap.rs) 并使用 3×3 局部加权质心提取亚像素坐标。

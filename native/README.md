# PoE 2 自动跟随助手 — Native Rust 运行时

本目录是项目的**唯一运行时**。仓库已整理为纯 Rust；旧 Python 实现（CustomTkinter GUI、HSV 颜色检测、训练与评测工具）保存在 tag `legacy-python-runtime`，不参与构建。

## 技术栈

| 模块 | 实现 |
|---|---|
| **屏幕捕获** | `windows-capture`（WGC 窗口级硬件捕获）+ Win32 `GetClientRect` 精确客户区，零硬编码偏移 |
| **视觉定位** | `ort` ONNX Runtime（TensorRT / CUDA / DirectML / CPU）+ 可插拔 `Detector` trait（YOLO11-P2 解析 + 2 通道关键点热力图） |
| **帧间跟踪** | 动态外观块 ZNCC 跟踪（Luma + R−B 双通道），ONNX 锚定后中间帧槽位即毫秒级跟踪 |
| **滤波预测** | 真实时间步长 `dt` 的 4 维卡尔曼，带跳变双帧确认与速度限幅 |
| **相机补偿** | 4× 下采样多 patch 中位数光流里程计，同时补偿玩家位置、面包屑轨迹与脱困判定 |
| **跟随导航** | 等距投影距离 + 面包屑 + Pure Pursuit + 卡地形侧向脱困 + P1 摇杆前馈 |
| **控制线程** | 与视觉完全解耦的 250Hz（4 ms）线程：原生 `XInputGetState` + `vigem-client` |
| **游戏状态** | `Client.txt` 监听（区域/加载/安全区）+ 顶部血条战斗判定 + P2 血球采样 + UI 面板状态 |
| **双输入防冲突** | HidHide 驱动/白名单/隐藏状态检测 + 独立 `xinput_probe` 自检 |
| **界面** | `egui`/`eframe` GPU 纹理实时预览 + 原生透明置顶鼠标穿透 Overlay |

## 构建与运行

```powershell
# 1. 获取 ONNX Runtime DirectML 运行时 DLL（约 16MB；已存在可跳过）
.\native\scripts\fetch_ort_directml.ps1

# 2. 运行（默认 DirectML，兼容 NVIDIA / AMD / Intel）
cargo run --release --manifest-path native/Cargo.toml

# CUDA 后端
cargo build --release --manifest-path native/Cargo.toml --no-default-features --features cuda

# TensorRT + CUDA 后端（最快）
cargo build --release --manifest-path native/Cargo.toml --no-default-features --features nvidia
```

产物为 `native/target/release/poe2-follower.exe`；`build.rs` 会把 `native/runtime/*.dll` 硬链接到同目录，因此可直接双击运行。配置写入进程工作目录下的 `poe2_follower_settings.json`。

### CUDA / TensorRT 运行时 DLL

这些 DLL 体积大、不入库。若本机 `native/runtime/` 已是完整集合则可跳过。否则需要一个**临时** Python 环境从 pip 取 DLL（取完即可删除，应用本身不依赖 Python）：

```powershell
uv venv .trt-env
uv pip install --python .trt-env\Scripts\python.exe onnxruntime-gpu tensorrt-cu13-libs nvidia-cudnn-cu13
.\native\scripts\sync_trt_runtime.ps1 -SitePackages .trt-env\Lib\site-packages
Remove-Item -Recurse -Force .trt-env
```

## 源码结构

```
native/src/
├── main.rs            # eframe 入口
├── lib.rs             # 模块导出
├── pipeline.rs        # WGC/Vision/Control 三线程编排 + 模型热加载
├── state.rs           # 跨线程快照类型（VisionSnapshot / ControlSnapshot / ...）
├── config.rs          # 全量 serde 配置 + ONNX 模型自动发现
├── game_log.rs        # Client.txt 监听（区域 / 加载 / 安全区）
├── capture/           # WGC 会话、帧邮箱、诊断录像
├── vision/            # ONNX 检测、NCC 跟踪、光流、卡尔曼、战斗 HUD、血球、热力图
├── control/           # 250Hz 仲裁、面包屑/纯追踪、菜单同步、支援技能、自动药水、HidHide
├── ui/                # egui 控制台（8 页）、预览、Overlay、手柄测试器
└── bin/xinput_probe.rs# HidHide 自检用独立探针
```

## 测试与调试

```powershell
# 100+ 单元测试（无 GPU / 无窗口依赖）
cargo test --release --manifest-path native/Cargo.toml

# 真实模型集成测试（需要 yolo_dataset/POE2.v5i.yolov11，缺失则跳过）
cargo test --release --manifest-path native/Cargo.toml -- --nocapture

# 多模型精度 + 延迟基准（需要 yolo_dataset/poe2_cleaned_v2）
cargo run --release --manifest-path native/Cargo.toml --example bench_models

# XInput 槽位探针：输出可见槽位位掩码，例如 3
cargo run --release --manifest-path native/Cargo.toml --bin xinput_probe
```

## 接入 2 通道关键点热力图模型

无需改代码：在界面中选择输出维度为 `[1, 2, H, W]`（通道 0 = P1、通道 1 = P2）的 `.onnx`，`ModelKind::Auto` 会自动切到热力图检测器并用 3×3 局部加权质心提取亚像素坐标。

## 注意

- `native/runtime/` 是本地 DLL 缓存，被 gitignore；不要提交。
- `runs/`（含生产模型 `best.onnx`）、`yolo_dataset/`、`models/` 同样不入库，缺失时需自行放置。
- 更深层的算法细节见 [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md)。

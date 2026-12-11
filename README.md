# PoE 2 自动跟随助手（Native Rust 版）

《流放之路 2》双人本地合作的 P2 自动跟随辅助。用 WGC 硬件捕获游戏窗口，ONNX Runtime 识别屏幕上 P1/P2 头顶标牌，再由 250Hz 独立控制线程通过 ViGEmBus 虚拟 Xbox 手柄驱动 P2 跟随 P1。

> 本仓库已整理为**纯 Rust**：历史上那套 Python + CustomTkinter 实现已于提交 `e7a69c2`（tag `legacy-python-runtime`）归档，需要查阅或取回时用 `git worktree add` / `git checkout legacy-python-runtime -- <path>` 即可。

## 核心能力

| 能力 | 说明 |
|---|---|
| **双目标视觉定位** | ONNX（TensorRT / CUDA / DirectML / CPU）识别 P1/P2 标牌；帧间用 NCC 外观块跟踪 + 光流补偿 + 变 dt 卡尔曼预测，推理只在必要时跑 |
| **智能跟随** | 等距投影距离判定、起停滞回、P1 摇杆前馈、面包屑 + Pure Pursuit 绕墙角、世界位移判定的卡地形脱困 |
| **自动冲刺** | PoE 2 长按闪避转疾跑（默认 B），带消抖、冷却、受伤禁用，可与 P1 同步 |
| **手动接管** | 推物理摇杆立即抢权，松开后冷却并平滑混回自动 |
| **遮挡镜像** | P1/P2 名牌被传送门、密集名牌遮挡时直接镜像 P1 摇杆，直到重新识别 |
| **菜单同步** | P1 的 View/Start/B 同步到 P2，含双摇杆径向轮盘镜像与面板失色自愈 |
| **支援技能** | 4 个槽位，双门控触发（HUD 交战态 / P1 出手）、LT 第二技能栏、蓄力保护 |
| **自动药水** | 采样 P2 血/ES/蓝球，按趋势与战斗态自动补瓶 |
| **战况感知** | 顶部血条解析出脱战 / 小怪 / BOSS，并动态收缩顶部排除区 |
| **区域感知** | 监听官方 `Client.txt`，识别城镇 / 藏身处 / 战斗地图与过图加载 |
| **原生界面** | `egui` 实时预览 + 透明鼠标穿透 Overlay + 诊断录像 |

## 系统要求

- Windows 10 1803+ / Windows 11（WGC 窗口捕获）
- Rust stable（`edition = 2024`，需 rustc ≥ 1.85）
- **ViGEmBus 驱动**（虚拟 Xbox 360 手柄，必装）
- 可选：[HidHide](https://github.com/nefarius/HidHide)（隐藏物理手柄，避免双输入冲突）
- 可选：NVIDIA GPU（TensorRT / CUDA 后端；DirectML 兼容任意显卡）
- 游戏需为**窗口化 / 无边框窗口**，窗口标题含 `Path of Exile 2`

## 快速开始

```powershell
# 1. 获取 ONNX Runtime 运行时 DLL（默认 DirectML，任意显卡可用，无需 Python）
.\native\scripts\fetch_ort_directml.ps1

# 2. 编译并运行（配置会写到当前目录的 poe2_follower_settings.json）
cargo run --release --manifest-path native/Cargo.toml
```

产物位于 `native/target/release/poe2-follower.exe`，同目录会有 `build.rs` 自动复制过去的一整套 DLL。

### 推理后端选择

| 后端 | 构建命令 | 说明 |
|---|---|---|
| DirectML（默认） | `cargo build --release --manifest-path native/Cargo.toml` | 兼容 NVIDIA / AMD / Intel，零额外配置 |
| CUDA | `--no-default-features --features cuda` | 需自备 CUDA 12/13 + cuDNN 9 DLL |
| TensorRT | `--no-default-features --features nvidia` | 最快（`1926×1208` 端到端约 7.5–8.1 ms）；DLL 获取见下 |

CUDA/TensorRT 的 DLL 可以用一个**临时** Python 环境从 pip 取出来（取完即可删除，应用本身不依赖 Python）：

```powershell
uv venv .trt-env
uv pip install --python .trt-env\Scripts\python.exe onnxruntime-gpu tensorrt-cu13-libs nvidia-cudnn-cu13
.\native\scripts\sync_trt_runtime.ps1 -SitePackages .trt-env\Lib\site-packages
Remove-Item -Recurse -Force .trt-env
```

## 配置

配置是一个全量 JSON（`poe2_follower_settings.json`），位置取决于**进程工作目录**：

- `cargo run ...`：写在仓库根目录
- 双击 `poe2-follower.exe`：写在 exe 所在目录

写入由 GUI 的保存动作触发；缺失字段会自动补默认值，因此可以手改。关键项：

| 字段 | 含义 |
|---|---|
| `model_path` | `.onnx` 模型路径；文件不存在时自动在 `runs/`、`models/` 下搜索 |
| `model_kind` | `Auto`（按输出张量自动判别 YOLO / 热力图）/ `YoloOnnx` / `HeatmapOnnx` |
| `execution_provider` | `Auto` / `TensorRt` / `Cuda` / `DirectMl` / `Cpu` |
| `conf_threshold` / `iou_threshold` | 置信度与 NMS 阈值 |
| `detect_interval` / `use_interframe_tracker` | ONNX 每隔几帧跑一次 / 是否启用 NCC 帧间跟踪 |
| `follow_distance` / `smooth_factor` / `lead_seconds` | 跟随距离、平滑、速度前馈 |
| `enable_stuck_recovery` / `use_pure_pursuit` | 脱困 / 面包屑路径跟随 |
| `enable_auto_sprint` 系列 | 自动冲刺 |
| `enable_menu_sync` 系列 | P1→P2 菜单同步 |
| `enable_support_skills` + `support_skill_1..4` | 支援技能 |
| `enable_auto_flask` 系列 | 自动药水 |
| `enable_client_log_watch` / `client_log_path` | `Client.txt` 监听（留空则自动定位） |

## 目录结构

```
poe2-vision/
├── native/                     # 唯一运行时（Rust）
│   ├── src/
│   │   ├── capture/            # WGC 采集、帧邮箱、诊断录像
│   │   ├── vision/             # ONNX 检测、NCC 跟踪、光流、卡尔曼、HUD 解析
│   │   ├── control/            # 250Hz 仲裁、Pure Pursuit、菜单/技能/药水
│   │   ├── ui/                 # egui 控制台与透明 Overlay
│   │   └── pipeline.rs         # 线程编排
│   ├── scripts/                # 运行时 DLL 获取 / 同步
│   ├── examples/bench_models.rs# 多模型精度与延迟基准
│   ├── tests/onnx_integration.rs
│   └── runtime/                # 本地 DLL（不入库）
├── runs/                       # 训练产物与生产模型 best.onnx（不入库）
├── models/                     # 预训练基础权重（不入库）
├── yolo_dataset/               # 数据集（不入库，Rust 集成测试依赖）
└── docs/ARCHITECTURE.md        # 架构与实现细节
```

## 调试与验证

```powershell
# 单元测试（100+ 条，覆盖 HUD 解析、仲裁、菜单同步、卡尔曼等）
cargo test --release --manifest-path native/Cargo.toml

# 需要 yolo_dataset/ 的集成测试（缺失会自动跳过）
cargo test --release --manifest-path native/Cargo.toml -- --nocapture

# 多模型精度/延迟基准
cargo run --release --manifest-path native/Cargo.toml --example bench_models

# 独立 XInput 可见性探针（HidHide 自检用）
cargo run --release --manifest-path native/Cargo.toml --bin xinput_probe
```

GUI 的「诊断」页可开启自动截图，产物落在 `debug_captures/`（含叠加了检测框与状态的原图 + sidecar JSON）。

## 常见问题

**检测不到 P1/P2**
确认 `model_path` 指向真实存在的 `.onnx`；GUI 状态栏会显示模型名与后端。首次加载较慢属于正常（TensorRT 需要构建引擎，之后走缓存）。

**虚拟手柄没反应**
装 ViGEmBus；确认游戏里 P2 绑定的是虚拟手柄；用 `xinput_probe` 检查槽位是否被其他设备占用。

**P1 走路正常但 P2 频繁停顿**
多为顶部血条排除区误伤——战斗 HUD 解析会自动在 0%/8%/16% 之间切换排除高度，若仍有问题可调 `top_exclude_ratio` 或关闭 `use_interframe_tracker` 观察。

**过图后卡住几百毫秒**
正常：`Client.txt` 的进入区域日志有延迟，程序用「血球消失→重现」的视觉判据提前结束过图状态。

## 关于旧 Python 实现

Python 版（CustomTkinter + HSV 颜色模板 + YOLO PyTorch）已完整保存于：

```powershell
git worktree add ../poe2-vision-legacy legacy-python-runtime
```

其中包含训练脚本（`training/`）、数据集评测（`tools/`）、调参 GUI 与评测 Web UI。若要重新训练或评测模型，从该 tag 取回对应目录即可；本仓库保留的 `runs/`、`yolo_dataset/`、`models/` 正是那套工具链的输入与产物。

## 许可

MIT License
# AGENTS.md

本文件面向在此仓库中工作的编码代理。**仓库是纯 Rust**，历史 Python 实现保存在 tag `legacy-python-runtime`，不参与构建，不要把它当作参考实现。

## 项目是什么

Path of Exile 2 双人本地合作的 P2 自动跟随辅助（Windows）。WGC 捕获游戏窗口 → ONNX Runtime 识别 P1/P2 头顶标牌 → 250Hz 独立控制线程经 ViGEmBus 虚拟 Xbox 手柄驱动 P2。界面与注释为中文。

## 构建与运行

```powershell
# 默认 DirectML 后端（必须先有 native/runtime/*.dll）
.\native\scripts\fetch_ort_directml.ps1
cargo run --release --manifest-path native/Cargo.toml

# CUDA / TensorRT
cargo build --release --manifest-path native/Cargo.toml --no-default-features --features cuda
cargo build --release --manifest-path native/Cargo.toml --no-default-features --features nvidia

# 测试（100+ 单元测试；集成测试缺少 yolo_dataset/ 时自动跳过）
cargo test --release --manifest-path native/Cargo.toml

# 模型精度/延迟基准、XInput 探针
cargo run --release --manifest-path native/Cargo.toml --example bench_models
cargo run --release --manifest-path native/Cargo.toml --bin xinput_probe
```

- Rust `edition = 2024`，需 rustc ≥ 1.85。
- `native/build.rs` 会把 `native/runtime/*.dll` 硬链接到 `target/<profile>/`，产物才能直接运行。
- 配置写入**进程工作目录**下的 `poe2_follower_settings.json`。

## 模块边界

| 路径 | 职责 | 注意 |
|---|---|---|
| `native/src/capture/` | WGC 会话、帧邮箱、诊断录像 | 帧邮箱是覆盖式的，不要改成队列 |
| `native/src/vision/` | ONNX 检测、NCC 跟踪、光流、卡尔曼、HUD 解析 | 全部输入是紧密 RGBA8，禁止假设 stride |
| `native/src/control/` | 250Hz 仲裁与各子状态机 | 与视觉完全解耦，只读快照 + 真实 dt |
| `native/src/game_log.rs` | `Client.txt` 监听 | 解析要容错，日志会缺失或延迟 |
| `native/src/ui/` | egui 控制台与透明 Overlay | 只能读快照，不得阻塞视觉/控制线程 |
| `native/src/pipeline.rs` | 线程编排 | 模型加载必须可取消、可复用 |
| `native/src/state.rs` | 跨线程快照类型 | 保持 POD + `Copy`，勿塞锁或堆引用 |
| `native/src/config.rs` | 全量 serde 配置 | 新字段必须带默认值，保持向后兼容 |

详细链路见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 约定

1. **注释写「为什么」**，不写「做什么」。已有中文注释解释了大量反直觉阈值（HUD 位置先验、菜单径向 95 ms 释放尾、发夹剪枝），修改时保留并更新。
2. **纯逻辑必须带单测**。HUD 解析、控制仲裁、菜单同步、卡尔曼都是无 GPU、无窗口依赖的纯函数，新增分支要补 `#[test]`。
3. **不引入 Python**。训练/评测工具已归档，不要在仓库里新增 `.py`、`requirements.txt`、venv 或调用 Python 的构建步骤。
4. **不改 `native/runtime/`**。那是本地 DLL 缓存，不入库，由 `native/scripts/*.ps1` 生成。
5. **不动 `runs/`、`models/`、`yolo_dataset/`**。它们是本地数据（不入库），Rust 集成测试与 `bench_models` 依赖其存在。
6. **性能敏感路径不做堆分配**。视觉与控制在毫秒级预算内，复用 buffer（`input_buf`、`prev_luma` 等），不要在 per-frame 代码里 `clone()` 大对象。

## 已知技术债（改到相关代码时可顺手处理）

- `ControlEngine::tick` 是 13 参数大函数，且每 tick 复制整份 `AppConfig`（含 `String`）；可改 `Arc<AppConfig>`。
- `native/src/ui/mod.rs` 4000+ 行、`native/src/vision/p2_vitals.rs` 2200+ 行，拆分需先补齐对应单测。
- HUD 位置先验是硬编码比例，PoE 2 大改 HUD 布局时需重测。

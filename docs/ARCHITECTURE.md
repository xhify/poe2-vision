# 架构与实现细节

本文档描述 `native/` 运行时的内部结构。它是唯一运行时；旧 Python 实现保存在 tag `legacy-python-runtime`，不参与构建。

## 1. 线程模型

```text
┌────────────────────┐   Arc<RawFrame>   ┌──────────────────────────────┐
│ WGC 采集线程        │ ────────────────► │ FrameMailbox（只保留最新 1 帧）│
│ windows-capture    │                   └──────────────┬───────────────┘
└────────────────────┘                                  │ take_blocking
                                                        ▼
                                          ┌──────────────────────────────┐
                                          │ Vision 线程                   │
                                          │ 视口裁剪 → HUD 排除 → ONNX     │
                                          │ → NCC → 光流 → 卡尔曼          │
                                          │ → 战斗 HUD / 血球 / 面板解析    │
                                          └──────────────┬───────────────┘
                                                         │ 写 RwLock
┌────────────────────┐                   ┌───────────────▼───────────────┐
│ Client.txt 监听线程 │ ─────────────────► │ SharedState（无锁读快照）      │
└────────────────────┘                   └───────────────┬───────────────┘
                                                         │ 读快照
                                          ┌──────────────▼───────────────┐
                                          │ 控制线程 250Hz（4ms）          │
                                          │ XInput 读 → 仲裁 → ViGEm 写    │
                                          └──────────────┬───────────────┘
                                                         │ XInput 信号
                                                         ▼
                                                   Path of Exile 2
┌────────────────────┐                   ┌───────────────────────────────┐
│ egui 主线程 / Overlay│ ◄─────────────── │ SharedState + preview_frame    │
└────────────────────┘                   └───────────────────────────────┘
```

编排在 [pipeline.rs](../native/src/pipeline.rs) 的 `FollowerEngine`：`new()` 触发异步模型加载，`start()` 拉起 WGC 会话、Vision 线程（`spawn_vision_thread`）与控制线程（`spawn_control_thread`），`stop()` 逐层 join。

三个关键决策：

1. **帧邮箱是「覆盖式」而非队列**。`FrameMailbox::publish` 直接替换槽位；Vision 慢就丢帧，绝不累积延迟。这是整套系统低延迟的前提。
2. **控制线程与推理完全解耦**。视觉 8 ms 还是 200 ms，都不影响 250Hz 的按键响应与手动接管；控制线程读的是最近一份视觉快照，并按真实 `dt` 外推。
3. **模型热切换可取消**。`reload_model_async` 用递增的 `model_request_id` 丢弃过期加载结果；`Stop → Start` 时把已加载的 detector 塞回 `loaded_detector_slot` 复用，避免每次启动重建 TensorRT 引擎。

## 2. 共享状态

定义在 [state.rs](../native/src/state.rs)，全部是纯 POD 快照，跨线程通过 `parking_lot::RwLock` 交换：

| 类型 | 内容 |
|---|---|
| `VisionSnapshot` | P1/P2 位置·速度·置信度·来源（ONNX / NCC / KF）、`CombatHudSnapshot`、`P2VitalsSnapshot`、`UiPanelsSnapshot`、帧序号与时间戳 |
| `ControlSnapshot` | 8 种控制模式、摇杆输出、冲刺/接管/脱困/镜像标志、菜单与技能/药水遥测、P1↔P2 距离 |
| `ClientLogSnapshot` | 区域 ID/名、区域类型、是否加载中、`loading_seq`、`zone_generation` |
| `RawFrame` | RGBA8 紧密排列像素 + 时间戳 + `capture_ms` + 序号 |

`ControlMode`：`Idle / Searching / AutoFollowDirect / AutoFollowTrail / BlindMirror / StuckRecovery / ManualOverride / Blending`，UI 与 Overlay 直接展示，便于线上诊断。

## 3. 采集层

见 [capture/mod.rs](../native/src/capture/mod.rs) 与 [capture/wgc.rs](../native/src/capture/wgc.rs)。

- **窗口级 WGC 捕获**，而非屏幕级拷贝；`resolve_window_client_rect` 用 `GetClientRect` + `ClientToScreen` 取得**精确客户区**，彻底消除硬编码标题栏偏移。
- 捕获回调里处理 **stride ≠ width×4** 的行对齐，产出紧密 RGBA；每 8 帧刷新一次客户区，窗口移动后 Overlay 仍对齐。
- 支持 `auto` / `window:<title>` / `monitor:N` 三种目标，UI 可枚举。
- [capture/recorder.rs](../native/src/capture/recorder.rs) 是诊断录像机：定时或失败触发时保存原图 + 叠加了检测框/轨迹/准星的可视化图 + sidecar JSON，并按 `auto_capture_max_files` 做环形清理；`is_dark_loading_frame` 用于识别过图黑屏。

## 4. 视觉层

入口 `VisionPipeline::process_frame`（[vision/mod.rs](../native/src/vision/mod.rs)）。

### 4.1 有效视口

`detect_active_vertical_bounds` 逐行采样（跳过 ≤10 px 的 Win11 外边框），判定上下纯黑 letterbox 并给出真实游戏区域；`detect_active_right_edge` **只裁对称的纯黑 pillarbox**，非对称暗色场景一律不裁。原因是 21:9 与带黑边的 16:9 会让「顶部 15%」的说法失真，所有后续高度比例都必须基于有效视口。

### 4.2 动态 HUD 排除

`HudExclusionBounds` 把顶部血条排除区限制在顶部 28%–72% 横向区间，并额外提供 `is_excluded_with_hint`：若该点与上帧跟踪位置距离在 185 px 内，**放行**。这让玩家向北走到血条区域时不会丢锁。

排除高度是动态的：由战斗 HUD 检测结果决定 `0%`（脱战）/ `~8%`（小怪血条）/ `~16%`（BOSS 战小怪血条被下压）。这比固定 15% 精确得多。

### 4.3 ONNX 检测器

[yolo_onnx.rs](../native/src/vision/yolo_onnx.rs)：

- **执行后端**按 TensorRT → CUDA → DirectML → CPU 顺序尝试，自动定位 `onnxruntime.dll`，TensorRT 使用独立 cache 目录。
- **手写 letterbox**：RGBA → 面积平均缩放 → 114 填充 → HWC→CHW + `/255`，复用预分配 `input_buf` 避免每帧分配。
- **兼容两种输出布局**：
  - YOLO11 经典 `[1, 4+nc, N]` → 转置、按类取最大、逐类 NMS
  - YOLO26 end-to-end `[1, max_det, 6]` → 已是 `xyxy + score + cls`，跳过 NMS
- **后处理同时应用**排除区与 `TrackHints` 豁免，返回 `RawDetection { p1, p2 }`。

`Detector` trait 是唯一的模型抽象；`ModelKind::Auto` 通过输出张量 rank/channel 自动选路：`[1, 2, H, W]` 走 [heatmap.rs](../native/src/vision/heatmap.rs)（2 通道关键点热力图，3×3 局部加权质心取亚像素），其余走 YOLO。**换模型无需改框架代码。**

### 4.4 帧间跟踪（NCC）

[template_tracker.rs](../native/src/vision/template_tracker.rs)：ONNX 高置信命中时截 24×24 外观块，存 **Luma + (R−B) 色差**双通道零均值归一化模板——金色 P1 与青色 P2 天然可分。中间帧在预测位置附近的 ROI 内做 ZNCC 搜索，release 下 <0.5 ms。

调度规则（`process_frame`）：

1. 若 NCC 命中且 `P1` 与 `P2` 不塌陷到同一点（距离 ≥12 px），直接采用 `DetectionSource::TemplateTrack`，**跳过 ONNX**；
2. 否则自增 `frames_since_onnx`，达到 `detect_interval` 或任一目标缺失时跑 ONNX，并用结果刷新模板；
3. 长时间无观测由卡尔曼 `KalmanCoast` 兜底，超过 `max_coast_sec`（0.65 s）判丢。

### 4.5 光流里程计

[optical_flow.rs](../native/src/vision/optical_flow.rs)：4× 盒式下采样 luma（抗锯齿），在 `x∈[16%,84%]`、`y∈[18%,70%]` 的「安全游戏带」内取 5×3 个 13×13 patch，逐块匹配 + 亚像素抛物线细化，取**中位数**作为整帧相机位移（排除怪物、法术、玩家等前景的离群值）。release 下约 0.3–0.6 ms。

得到 `camera_delta` 后同时作用于三处：两个卡尔曼状态（`compensate_camera`）、整条面包屑轨迹（`BreadcrumbTrail::compensate_camera`）、脱困判定的世界位移基准。**没有这一步，相机跟随移动会被误判成玩家移动，导致绕圈与误触发脱困。**

### 4.6 变 dt 卡尔曼

[kalman.rs](../native/src/vision/kalman.rs)：4 维状态 `[px, py, vx, vy]`，`F(dt)` 与 `Q(dt)` 都用真实秒数构造，因此 16 ms 与 60 ms 的检测间隔不会让速度估计失真（旧的定步长实现会）。

保护机制：

| 机制 | 参数 | 作用 |
|---|---|---|
| 跳变门限 | `jump_gate_px = 260` | 单帧大跳不立即采纳，需要第二帧一致观测确认（传送/重捕获） |
| 速度限幅 | `max_speed = 2400 px/s` | 抑制噪声导致的速度尖峰 |
| 测量降权 | NCC 观测方差 ×2.2 | 让外观跟踪的权重低于 ONNX |
| 滑行上限 | `max_coast_sec = 0.65` | 超时即判丢，交回搜索逻辑 |
| 外推接口 | `predict_at(dt)` | 控制线程用它把位置外推到「当前这一刻」，不修改内部状态 |

### 4.7 HUD 解析

三套独立的像素启发式，均无模型依赖、均在 0.1 ms 量级：

| 模块 | 位置先验 | 用途 |
|---|---|---|
| [combat_hud.rs](../native/src/vision/combat_hud.rs) | BOSS 血条 `y≈5.8–7.1%`、小怪左右血条 `y≈4.5–5.5%`、BOSS 战下压血条 `y≈12.5–13.9%` | 判定脱战 / 小怪 / BOSS；驱动排除区动态收缩；用「左侧 18% 必须有红填充」「列覆盖率」「中心实心度」排除橙色法术爆炸误判 |
| [p2_vitals.rs](../native/src/vision/p2_vitals.rs) | 血球相对视口高度先验 `0.12417 / 0.11917 / 0.08042` | 采样 P2 的 Life / 外圈 ES / Mana 比例；**自动校准**：在 `Δx∈[40,85]px`、`Δy∈±5px` 内搜索中央金色分割线，锁定后滚动 `×0.82 + 候选 ×0.18` 平滑并做 1 px 抛物线细化，因此 16:9 / 16:10 / 21:9 与任意 UI 缩放都能用 |
| `UiPanelsSnapshot` | 两条水平 UI 分隔线（顶部 8–11%、底部 91–94%）+ 内侧竖边 | 两阶段判定面板是否打开：先用血球判定合作 HUD（含暂停压暗、0 血死亡、单人 HUD 区分），血球被遮时再用 UI chrome（界面框架、边框）结构补判 |

`p2_vitals.rs` 还区分「血球可见 → 键位/UI 就绪」与「血球不可见 → 过图/暂停」，是控制层安全门控的输入。

## 5. 控制层

[control/mod.rs](../native/src/control/mod.rs) 的 `ControlEngine::tick(dt, now, cfg, vision, p1_pad, p2_pad, in_safe_zone)`，250Hz 调用。顺序即优先级：

1. **手动接管**：物理摇杆幅度 > `override_threshold` 立即夺权；松开后 `override_cooldown` 内继续放权，末尾 `override_blend_sec` 内线性混回自动。
2. **距离与迟滞**：用 `iso_distance`（Y 轴 × `ISO_Y_SCALE = 1.38`）折算地面距离；起步 = `follow_distance + 28px`（战斗 +40），停止 = `−12px`。
3. **路径**：优先 `Pure Pursuit` 跟踪面包屑；否则直线冲向 P1；P1 不可见时沿轨迹末端前进。
4. **前馈**：`enable_p1_stick_feedforward` 时把 P1 实际推杆方向按 0.20–0.30 权重混入，解决「P1 起步、P2 慢半拍」。
5. **模式与限幅**：目标幅度按 `dt` 指数平滑（`smooth_factor`），最后一道 slew-rate 限制。
6. **后置叠加**：遮挡镜像、冲刺、菜单同步、P1 同步修饰键、支援技能、自动药水。

### 5.1 面包屑与 Pure Pursuit

[breadcrumb.rs](../native/src/control/breadcrumb.rs)：48 节点 / 2.8 s 环形缓冲。

- `record_p1` 按 `breadcrumb_spacing`（默认 36 px）稀疏采样；相邻点距离 >600 px（传送/换图）直接清空轨迹。
- **发夹剪枝**：P1 折返到 1.9×spacing 内的旧点时截断死胡同，P2 走捷径而不是跟着走进死角。
- `prune_reached` 单调前进剪枝，保证 P2 不回头追身后的漂移点。
- `pure_pursuit_target` 只在 **P1 路径相对起点-终点直弦的垂直偏移 ≥75 px 且线段长度 ≥45 px** 时才启用路径跟随；直路一律直线冲刺。这是「不绕圈」的关键闸门。
- `iso_distance` 用于所有距离判定，避免等距视角下「上下走」被低估。

### 5.2 脱困

`StuckRecovery` 用**扣除相机位移后的世界位移**判断是否真卡住；触发后按 `preferred_sidestep_sign`（沿 P1 面包屑弯曲方向）选择侧向脱出方向，而不是随机抖动。

### 5.3 自动冲刺

PoE 2 的「长按闪避键 → 转疾跑」被抽象成状态机：起始距离 `sprint_start_distance`、停止距离 `sprint_stop_distance` 构成迟滞；`SPRINT_ARM_SEC = 0.25` 消抖避免战斗中单次闪避误触发；`sprint_disable_in_combat` 与受伤后 3 s 禁用防打断；`sprint_sync_with_p1` 在 P1 持续按住冲刺键 ≥0.30 s 时同步。

### 5.4 遮挡镜像

P1/P2 任一丢失持续 ≥`0.22 s`、且 UI 判定双血球可见（确认不是开面板/暂停）时，直接镜像 P1 左摇杆（死区 6500）直到重新识别，模式标记为 `BlindMirror`。

### 5.5 菜单同步

[menu_sync.rs](../native/src/control/menu_sync.rs) 是最复杂的状态机之一：

- **双摇杆径向轮盘**：P1 长按 View/Start ≥0.09 s 后镜像 **LS + RS + A 确认**；释放时保持最后角度 **95 ms**，防止 P2 收到 `(0,0)` 快照取消选择。
- **短按/长按区分**：短按 Back 在视觉不同步时被抑制，让 P1 直接对齐 P2，而长按仍可开轮盘。
- **视觉确认的 B 关闭**：只有画面确认 P1 面板真的消失（`p1_globe_visible` 持续 ≥0.08 s）才给 P2 发 B，避免关闭子菜单。
- **滞留自愈**：P2 面板在 P1 已关闭后仍然存在 ≥0.85 s 时自动补 B（3 次快速重试 + 退避）。
- **漏开重试**：P1 短按打开 0.55 s 后若 P2 没开，补一次 Back。

### 5.6 支援技能

[support_skills.rs](../native/src/control/support_skills.rs)：4 槽位，每槽独立 `SkillButton`（X/Y/A/B/LB/RB/LT/RT）+ `hold_lt`（第二技能栏）+ 冷却 + 按住时长（60–6000 ms）+ 作用域（`AnyCombat` / `MobsOnly` / `BossOnly`）。

触发门控三选一：`HudOrP1Skill`（交战或 P1 出手）、`HudOnly`（只信 HUD）、`StrictHudAndP1`（两者都要）。P1 出手判定刻意只用 **X / Y / LB / RB**（`P1_DEDICATED_SKILL_MASK`），排除 A 键——PoE 2 的 A 同时是拾取/开箱/进传送门。`hold_ms ≥ 350` 视为蓄力/引导，会进入 `channeling_protected`：不被打断、可暂停跟随。

### 5.7 自动药水

[auto_flask.rs](../native/src/control/auto_flask.rs)：20 Hz 滚动窗口（16 槽 ≈0.75 s）算生命/魔力斜率，区分「刚受击骤降」与「药效中的回升」；`flask_wait_while_recovering` 让药效结束后仍在回升时不重复喝；急血可 `life_flask_emergency_bypass` 绕过战斗门控。门控包含 HUD 稳定、安全区、菜单暂停、手动接管。

### 5.8 输出与双输入防冲突

[vigem_output.rs](../native/src/control/vigem_output.rs) 封装 `vigem-client`，写的是完整 XInput 报文字段（摇杆、扳机、按键位掩码）。物理输入来自 [gamepad_input.rs](../native/src/control/gamepad_input.rs) 的原生 `XInputGetState`（不依赖 `inputs` 库）。

[HidHide](../native/src/control/hidhide.rs) 负责让游戏只看到虚拟手柄：检测驱动/服务/白名单状态，并调用独立的 `xinput_probe.exe` 自检「非白名单进程能看到几个槽位」——因为探针进程本身不在白名单里，看到的正是游戏看到的。

## 6. 游戏日志

[game_log.rs](../native/src/game_log.rs) 增量 tail 官方 `Client.txt`，解析 `Connecting to instance server` / `Generating level N` / `You have entered ...` 等行，产出 `ClientLogSnapshot`：

- `zone_kind`：`Town` / `Hideout` / `CombatArea` / `Unknown`，`classify_area_id` 认内部 ID（含藏身处、`_town`、`kingsmarch` 等），`classify_zone_name` 认中/英/繁显示名。
- `is_loading` 与 `loading_seq`：过图开始即置位，用于暂停跟随、重置跟踪器。
- `zone_generation`：区域变更时递增，控制层据此清空面包屑与卡尔曼状态。

由于日志有延迟或偶发缺失，控制层还叠加了**视觉过图早清**：HUD 血球消失后重新出现 ≥0.20 s，或双方玩家同时重新出现，即视为过图完成。

## 7. 配置系统

[config.rs](../native/src/config.rs) 的 `AppConfig` 是一个 `#[serde(default)]` 的全量结构，约 90 个字段，落盘为进程工作目录下的 `poe2_follower_settings.json`。

- 枚举字段（`SprintButton` / `SkillButton` / `FlaskButton` / `SyncModifierButton` / `SupportTriggerMode` / `SkillCombatScope`）各自携带 `label()` / `button_mask()`，UI 直接复用，避免字符串魔法。
- `load()` 时若 `model_path` 不存在，会调 `discover_default_onnx_model()` 在 `runs/`、`models/` 等位置搜索并回退。
- GUI 修改后即时 `save()`；运行时热更新走 `Arc<RwLock<AppConfig>>`。

## 8. 界面与覆盖层

[ui/mod.rs](../native/src/ui/mod.rs) 是 `eframe`/`egui` 应用，左侧导航 8 页：监控、通用、视觉、跟随、战斗、手柄、诊断、日志。预览由 [ui/preview.rs](../native/src/ui/preview.rs) 维护 GPU 纹理，叠加检测框、轨迹、准星与 HUD 状态胶囊；[ui/overlay.rs](../native/src/ui/overlay.rs) 是透明、置顶、鼠标穿透的原生覆盖窗口，与游戏客户区对齐。

[ui/gamepad_tester.rs](../native/src/ui/gamepad_tester.rs) 提供按键/摇杆实时表，便于确认物理手柄槽位与 HidHide 配置。

## 9. 测试策略

```powershell
cargo test --release --manifest-path native/Cargo.toml
```

- 100+ 条 `#[test]` 分布在 19 个模块，覆盖 HUD 解析几何、控制仲裁优先级、菜单同步时序、卡尔曼跳变确认、排除区豁免等**纯逻辑**部分，全部不依赖游戏窗口与 GPU。
- [tests/onnx_integration.rs](../native/tests/onnx_integration.rs) 用 `yolo_dataset/POE2.v5i.yolov11/valid` 做真实模型精度验证；数据集缺失时自动跳过。
- [examples/bench_models.rs](../native/examples/bench_models.rs) 对多个 `.onnx` 跑精度 + 延迟基准，输出可直接对比的报告。

## 10. 已知限制

1. **控制 `tick` 是 13 参数大函数**，且每 tick `config.read().clone()` 复制整份配置（含 `String`）。250Hz 下每秒 250 次堆分配，是当前最明显的优化点（可换 `Arc<AppConfig>` + `arc_swap`）。
2. **HUD 解析依赖位置先验**。血球自动校准能吸收分辨率与 UI 缩放差异，但 PoE 2 若大改 HUD 布局（例如移动血球位置）需要重测先验比例。
3. **视觉过图判定是启发式**。极端情况下（过图后立刻进入战斗且血条颜色异常）可能提前或延后结束过图状态。
4. **`runs/`、`yolo_dataset/`、`models/` 不入库**。仓库 clone 后没有模型，需自行放置 `.onnx`；集成测试与 `bench_models` 也需要数据集才完整运行。
5. **TensorRT 首次运行慢**。首次会构建引擎并写入 `trt_cache/`，之后才走缓存。

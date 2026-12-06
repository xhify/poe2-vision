# 传统 CV 玩家检测器设计

日期：2026-05-23
状态：等待用户审阅
目标项目：`F:\poe_tools\poe2-vision`

## 目标

在不进行大规模模型训练的前提下，提高 P1/P2 识别稳定性。方案是把当前单次颜色 / 模板决策路径替换为一个可解释、可回放、可安全接入实时跟随闭环的传统计算机视觉检测器。

第一阶段的成功目标是当前 `debug_failures` 样本集。任何实时控制改动被信任之前，实现必须先证明：这些已保存的失败帧，可以在模拟真实运行时 ROI 和跟踪状态的离线 replay 中被稳定恢复。

## 非目标

- 不训练或微调新的 YOLO 模型。
- 不替换现有 `dxcam` / `mss` 截图后端。
- 不修改手柄控制策略，除非只是消费更稳定的 P1/P2 位置估计。
- 第一轮实现不新增 GUI 工作流。
- 本工作不把 OBS 作为依赖或截图后端。

## 当前证据

最近的实时日志显示：截图稳定，但 P1 识别不稳定。

- 使用 `DXCAM` 时，`Capture` 通常在 8-25 ms，说明截图不是主要故障点。
- `Detect` 通常在 15-35 ms，但恢复时会出现 70 ms 以上尖峰，偶尔超过 190 ms。
- P2 置信度通常稳定在 0.65-0.86。
- P1 经常掉到 0.00，然后短暂恢复。

已保存的 `debug_failures` metadata 显示，最近大多数失败是 `mode=color` 且 `lost_label=P1`。人工检查图像可以看到，很多帧里 P1/P2 标记肉眼可见。用现有 `color` 检测器做一次快速离线 replay，20 张抽样失败图中 P1/P2 都能被找到。这说明单帧全屏颜色候选机制经常能看到标记。更可能的运行时故障是当前 ROI / fallback 策略：`detect_hybrid_roi` 只有在两个玩家都丢失时才回退到全屏搜索，所以当 P1 单独丢失但 P2 仍被检测到时，P1 可能被困在陈旧 ROI 里，无法恢复。

## 设计概览

新检测器采用分阶段传统 CV 管线：

```text
Frame
  -> 预处理帧缓存
  -> UI 排除 mask
  -> P1/P2 颜色与结构候选生成
  -> 候选打分
  -> P1/P2 联合分配
  -> 有状态恢复与身份保护
  -> 稳定位置、置信度、debug 解释
```

设计目标是保持快速路径便宜。正常帧只在稳定 track 附近的小 ROI 搜索。扩展 ROI 和全帧恢复只在玩家丢失或当前分配有歧义时使用。

## 组件

### 1. 预处理帧缓存

创建一个轻量 prepared-frame 对象，每帧只转换一次：

- BGR 原始帧引用
- 带现有饱和度增强的 HSV 帧
- 灰度帧
- CLAHE 灰度帧
- UI mask
- 帧尺寸和缩放值

这样可以避免候选生成、模板匹配、replay、overlay 写入时重复做颜色空间转换。

### 2. UI 排除 Mask

检测器在生成候选前应屏蔽稳定 UI 区域：

- 顶部黑边和任意黑色捕获边框
- 左下和右下技能 / 资源 UI
- 右侧任务追踪面板
- 右上小地图面板
- 顶部中央怪物血条区域

第一版可以使用基于比例的确定性 mask，因为当前捕获基本是 1926x1448 左右的完整游戏窗口。mask 必须从帧尺寸计算，不能写死像素，以便适配相近分辨率。

UI mask 只应用于候选生成和打分，不能原地修改源图像。

### 3. 候选模型

引入显式候选表示。检测器不应跨模块返回原始 contour tuple。

字段：

- `class_hint`：`P1` 或 `P2`
- `center`：`(x, y)`
- `bbox`：`(x, y, w, h)`
- `area`：contour 面积
- `color_score`：来自 HSV mask 强度和 contour 质量的分数
- `shape_score`：来自标记尺寸和宽高比的分数
- `template_score`：可选模板匹配分数
- `motion_score`：可选的历史 track 兼容性分数
- `ui_penalty`：与 UI 排除区重叠的惩罚
- `score`：最终加权分
- `reason`：用于 debug 报告的简短解释

候选分数应是连续值。弱模板分数应该降低置信度，而不是直接丢弃一个其他特征合理的候选。

### 4. 候选生成

从三类传统 CV 来源生成候选：

1. P1 HSV 候选：使用与当前 `P1_HSV_LOWER` / `P1_HSV_UPPER` 兼容的黄 / 金色 profile。
2. P2 HSV 候选：使用当前青 / 蓝色 profile。
3. 轻量结构候选：来自标记大小区域附近的局部亮度 / 边缘模式。

第一版应让第 3 类保持最小范围：可以在颜色候选周围计算形状和边缘密度特征，而不是全帧扫描纯结构候选。这样范围更集中，也能避免昂贵的假阳性搜索。

### 5. 搜索策略

运行时搜索分层：

- `track_roi`：稳定 track 附近的小 ROI，用于正常帧。
- `expanded_roi`：某一玩家丢失时，围绕该玩家旧位置的较大 ROI。
- `peer_recovery_roi`：从仍被检测到的另一名玩家推导出的恢复搜索区域。
- `full_frame_recovery`：ROI 恢复后仍丢失，或两个玩家都丢失时，在非 UI 游戏区域做全帧搜索。

关键行为变化是单目标恢复。如果 P1 丢失但 P2 已检测到，检测器不能等到 P2 也丢失才搜索陈旧 P1 ROI 之外的区域。

### 6. 联合分配

不要独立选择 P1 和 P2。应构造候选对，并对候选对打分。

候选对打分包含：

- P1/P2 候选分数之和
- P1/P2 中心几乎重合时的惩罚
- 两者距离不合理过大时的惩罚
- 某个候选与历史稳定 track 冲突且置信度不足时的惩罚
- 两个候选都与近期运动一致时的奖励

如果只有某一类有候选，检测器可以返回单类观测，但必须把缺失类别标记为 missing，并避免用另一名玩家的位置覆盖其稳定 track。

### 7. 跟踪与身份保护

将逐帧原始检测与控制使用的稳定位置分开：

- `raw_detection`：当前帧最佳候选或候选对。
- `stable_track`：跟随控制器使用的位置。

更新规则：

- 高置信度且运动兼容的观测立即更新。
- 中等置信度观测只有在空间上合理时更新。
- 大跳变需要连续 2 帧兼容观测，才能替换稳定 track。
- 拒绝 P1/P2 近距离 collapse。
- 低置信度单帧观测可以出现在 debug 输出中，但不能更新控制 track。

这能防止瞬时假阳性污染 `last_p1_pos` 或 `last_p2_pos`。

### 8. Debug Replay 与报告

新增一个关注运行时等价性的 replay 工具，与现有无标签 saved-sample replay 分离：

```text
tools/replay_classical_cv_runtime.py
  debug_failures
  -> .tmp/classical_cv_runtime_replay/summary.json
  -> .tmp/classical_cv_runtime_replay/details.json
  -> .tmp/classical_cv_runtime_replay/summary.md
  -> .tmp/classical_cv_runtime_replay/overlays/*.png
```

replay 必须按时间顺序处理帧，保留模拟的上一帧位置，并执行与实时检测相同的分阶段 ROI / 恢复逻辑。报告必须包含：

- 双目标检测率
- P1 检测率
- P2 检测率
- collapse 次数
- recovery mode 计数
- mean / p95 latency
- 每帧被选中的候选与拒绝原因

Overlay 图像必须绘制：

- 当前 ROI
- 所有 top candidates
- 被选中的 P1/P2
- 如适用，被拒绝的 near-collapse pair
- 置信度和 recovery mode 文本

### 9. 实时接入

replay 通过后，将该检测器接入为 `FollowerBot` 的 color-mode 实现。

实时循环应该调用一个有状态 detector 对象，而不是继续在 `auto_follow.py` 里手动管理 `last_p1_pos` 和 `last_p2_pos`。为了限制风险，第一版接入可以保持对外结果形状：

```python
p1_pos, p1_conf, p2_pos, p2_conf = detector.detect(img)
```

第一版中 `auto_follow.py` 可以继续应用现有 ghost-frame 逻辑，但 ROI 恢复和候选分配的所有权应该转移到 detector 模块。

## 文件级设计

- `classical_cv_detector.py`
  - 新的有状态 detector、预处理帧缓存、候选生成、打分、搜索分层、联合分配和 debug 结构。
- `color_detector.py`
  - 保留现有常量和 legacy functions。尽量复用 HSV profiles。第一版避免大规模重写。
- `auto_follow.py`
  - 为 color mode 实例化新 detector，并在实时循环中调用。
- `tools/replay_classical_cv_runtime.py`
  - 新的运行时等价 replay 与 overlay 报告工具。
- `tests/test_classical_cv_detector.py`
  - 覆盖候选打分、UI mask、候选对分配和身份保护的单元测试。
- `tests/test_classical_cv_runtime_replay.py`
  - 覆盖样本排序、报告写入和 replay summary 字段的工具测试。

## 测试策略

测试不依赖实时游戏窗口。

自动化测试：

- UI mask 会排除底部 HUD、右侧任务面板、小地图和顶部中央血条区域。
- 候选打分会把标记大小的黄 / 青色 blob 排在大型 UI 类 blob 前面。
- 候选对分配会拒绝 P1/P2 collapse 到同一点。
- P1 丢失而 P2 仍存在时，单目标恢复会搜索陈旧 ROI 之外的区域。
- Stable track 会拒绝大幅低置信度跳变，并接受高置信度合理移动。
- Replay 工具会写出 `summary.json`、`details.json`、`summary.md` 和 overlays。

人工 / 数据支撑检查：

- 在 `debug_failures` 上运行 runtime replay。
- 检查仍失败帧的 overlay 图像。
- 运行短实时会话，并与之前 P1 dropout 日志比较稳定性。

## 验收标准

- `debug_failures` runtime replay 在当前样本集上达到至少 95% 双目标检测率。
- 当前样本集上 P1/P2 collapse 次数为 0。
- 正常 ROI 帧保持在当前 color path 的同一性能等级。
- Full-frame recovery 只在玩家丢失或分配有歧义时使用。
- 每帧 debug 输出能解释被选中和被拒绝的候选。
- 如测试期间需要，live color mode 可以通过小范围代码级 fallback 切回 legacy detector。

## 风险与缓解

### 风险：规则过拟合当前地图光照

缓解：HSV 阈值保持宽松，使用多特征打分，并在暗色和亮色保存帧上验证。保存每帧原因，避免靠猜测诊断失败。

### 风险：Full-frame recovery 造成延迟尖峰

缓解：只在 ROI 失败后使用 full-frame recovery。记录 recovery mode 和 latency，使行为可测量。

### 风险：有状态 detector 隐藏 bug

缓解：提供确定性的 runtime replay 和状态转移单元测试。在 debug 输出中区分 raw detection 与 stable track。

### 风险：现有 replay 工具不是运行时等价

缓解：新增专用 runtime replay 工具，而不是把无标签 saved-sample replay 扩展到超出当前职责。

## 实施顺序

1. 添加测试和运行时等价 replay 骨架。
2. 添加 prepared-frame 和 UI-mask 基础组件。
3. 添加候选模型、打分和候选对分配。
4. 添加有状态搜索分层和身份保护。
5. 为 `debug_failures` 生成 overlays 和 replay reports。
6. 将有状态 detector 接入 `auto_follow.py` 的 color mode。
7. 实时测试前，先运行针对性测试和 replay 验证。

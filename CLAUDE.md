# CLAUDE.md

本仓库是**纯 Rust** 项目（`native/`），旧 Python 实现已归档到 tag `legacy-python-runtime`。

**工作指引统一维护在 [AGENTS.md](AGENTS.md)** —— 构建/测试命令、模块边界、编码约定、已知技术债都在那里，请先读它。

补充两点：

- 架构与各算法链路的来龙去脉见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
- 设备相关前置条件：Windows 10 1803+、ViGEmBus 驱动、游戏窗口化；DirectML 后端需要先跑 `native/scripts/fetch_ort_directml.ps1`。
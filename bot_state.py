"""
Bot state and controller interface definitions.
Provides a clean API boundary between GUI and bot logic.
"""
from dataclasses import dataclass
from typing import Optional, Tuple, Callable, Protocol
import numpy as np


@dataclass(frozen=True)
class BotState:
    """Read-only snapshot of the bot's current state."""
    running: bool = False
    detection_mode: str = "color"  # "color" or "yolo"
    active_capture_backend: str = "mss"
    gamepad_connected: bool = False
    yolo_ready: bool = False
    has_capture: bool = False
    override_active: bool = False


@dataclass
class BotConfig:
    """Typed configuration for bot parameters."""
    follow_distance: int = 150
    smooth_factor: float = 0.15
    random_noise: int = 3000
    threshold: int = 150
    override_threshold: int = 3000
    override_cooldown: float = 1.5
    override_blend: float = 0.5


# Type aliases for callbacks
DetectionCallback = Callable[
    [Optional[np.ndarray],  # frame
     Optional[Tuple[int, int]],  # p1_pos
     float,  # p1_conf
     Optional[Tuple[int, int]],  # p2_pos
     float,  # p2_conf
     Optional[Tuple[int, int]],  # direction
     Optional[str]],  # log_msg
    None
]
LogCallback = Callable[[str], None]
GamepadStatusCallback = Callable[[str, str], None]  # (status, message)


class BotController(Protocol):
    """Interface contract between GUI and bot logic."""

    def start(self, controller_index: Optional[int] = None) -> None: ...
    def stop(self) -> None: ...
    def get_state(self) -> BotState: ...
    def get_last_frame(self) -> Optional[np.ndarray]: ...

    # Configuration
    def update_config(self, config: BotConfig) -> None: ...
    def set_detection_mode(self, mode: str, model_path: Optional[str] = None) -> bool: ...
    def set_capture_backend(self, backend: str) -> None: ...
    def set_capture_target(self, target: str) -> None: ...
    def set_overlay_enabled(self, enabled: bool) -> None: ...
    def set_debug_enabled(self, enabled: bool) -> None: ...
    def set_auto_save_failures(self, enabled: bool) -> None: ...

    # Callback registration
    def on_detection(self, callback: DetectionCallback) -> None: ...
    def on_log(self, callback: LogCallback) -> None: ...
    def on_gamepad_status(self, callback: GamepadStatusCallback) -> None: ...

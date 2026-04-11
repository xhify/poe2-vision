import customtkinter as ctk
import threading
import time
import os
import random
import logging
import cv2
import numpy as np
from PIL import Image, ImageTk
from auto_follow import FollowerBot
from gamepad_reader import GamepadReader
from settings_manager import get_settings
from design_system import Colors, Fonts, Spacing, Size

logger = logging.getLogger('GUI')

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("PoE 2 自动跟随助手")
        self.geometry(f"{Size.DEFAULT_WINDOW_W}x{Size.DEFAULT_WINDOW_H}")
        self.resizable(True, True)
        self.minsize(Size.MIN_WINDOW_W, Size.MIN_WINDOW_H)

        # Load settings
        self.settings = get_settings()

        # Initialize Bot
        self.bot = FollowerBot()
        
        # Register GUI callbacks via BotController interface
        self.bot.on_detection(self._on_detection_update)
        self.bot.on_log(self._on_log_message)
        
        # Apply loaded settings to bot
        self._apply_settings_to_bot()
        
        # --- Main Two-Column Layout ---
        self.grid_columnconfigure(0, weight=0)  # Left column (settings) - fixed width
        self.grid_columnconfigure(1, weight=1)  # Right column (visualization) - expandable
        self.grid_rowconfigure(0, weight=1)

        # === LEFT PANEL: Settings ===
        self.frame_left = ctk.CTkFrame(self, width=Size.LEFT_PANEL_WIDTH)
        self.frame_left.grid(row=0, column=0, padx=(Spacing.MD, Spacing.SM), pady=Spacing.MD, sticky="nsew")
        self.frame_left.grid_propagate(False)
        self.frame_left.grid_columnconfigure(0, weight=1)

        # Title
        self.label_title = ctk.CTkLabel(self.frame_left, text="P2 自动跟随助手", font=Fonts.TITLE_1)
        self.label_title.grid(row=0, column=0, padx=Spacing.MD, pady=(Spacing.MD, Spacing.XS))

        # Status row
        status_frame = ctk.CTkFrame(self.frame_left, fg_color="transparent")
        status_frame.grid(row=1, column=0, padx=Spacing.MD, pady=(0, Spacing.SM), sticky="ew")
        status_frame.grid_columnconfigure(0, weight=1)

        self.label_status = ctk.CTkLabel(status_frame, text="● 已停止", text_color=Colors.ERROR, font=Fonts.BODY_SMALL)
        self.label_status.grid(row=0, column=0, sticky="w")

        _gp_connected = self.bot.get_state().gamepad_connected
        self.label_gamepad_status = ctk.CTkLabel(
            status_frame,
            text="● 手柄已连接" if _gp_connected else "● 手柄未连接",
            text_color=Colors.SUCCESS if _gp_connected else Colors.ERROR,
            font=Fonts.BODY_SMALL,
        )
        self.label_gamepad_status.grid(row=0, column=1, sticky="e")

        self.bot.on_gamepad_status(self._on_gamepad_status_change)

        # Start/Stop Button
        self.btn_toggle = ctk.CTkButton(
            self.frame_left, text="▶ 启动", command=self.toggle_bot,
            height=Size.BUTTON_LG, font=Fonts.BUTTON,
            fg_color=Colors.SUCCESS, hover_color=Colors.SUCCESS_HOVER,
        )
        self.btn_toggle.grid(row=3, column=0, padx=Spacing.XL, pady=Spacing.SM, sticky="ew")

        # --- Settings Frame (Scrollable) ---
        self.frame_settings = ctk.CTkScrollableFrame(self.frame_left)
        self.frame_settings.grid(row=4, column=0, padx=Spacing.SM, pady=Spacing.SM, sticky="nsew")
        self.frame_left.grid_rowconfigure(4, weight=1)
        self.frame_settings.grid_columnconfigure(0, weight=1)

        # Controller Selection
        self.lbl_ctrl = ctk.CTkLabel(self.frame_settings, text="监听手柄 (Input Controller):", font=Fonts.BODY)
        self.lbl_ctrl.grid(row=0, column=0, padx=Spacing.MD, pady=(Spacing.MD, 0), sticky="w")
        
        # Controller selection frame (combobox + refresh button)
        self.frame_ctrl = ctk.CTkFrame(self.frame_settings, fg_color="transparent")
        self.frame_ctrl.grid(row=1, column=0, padx=10, pady=(0, 15), sticky="ew")
        self.frame_ctrl.grid_columnconfigure(0, weight=1)
        
        self.ctrl_list = GamepadReader.list_gamepads()
        ctrl_names = [f"{i}: {g.name}" for i, g in enumerate(self.ctrl_list)]
        if not ctrl_names:
            ctrl_names = ["未检测到手柄 (No Gamepad)"]
            
        self.combo_ctrl = ctk.CTkComboBox(self.frame_ctrl, values=ctrl_names, command=self._on_controller_change)
        self.combo_ctrl.grid(row=0, column=0, padx=(0, 5), sticky="ew")
        
        self.btn_refresh_ctrl = ctk.CTkButton(self.frame_ctrl, text="Refresh", width=60, command=self._refresh_gamepad_list, font=Fonts.BODY_SMALL)
        self.btn_refresh_ctrl.grid(row=0, column=1, padx=0)
        
        # Restore saved controller selection
        saved_idx = self.settings.get("controller_index", 0)
        if saved_idx < len(ctrl_names) and ":" in ctrl_names[0]:
            self.combo_ctrl.set(ctrl_names[saved_idx])
        else:
            self.combo_ctrl.set(ctrl_names[0])

        # Detection Mode Selection
        self.lbl_detection = ctk.CTkLabel(self.frame_settings, text="检测方式 (Detection Mode):", font=Fonts.BODY)
        self.lbl_detection.grid(row=2, column=0, padx=Spacing.MD, pady=(Spacing.MD, 0), sticky="w")
        
        detection_modes = ["颜色检测 (Color)", "YOLO 神经网络"]
        self.combo_detection = ctk.CTkComboBox(self.frame_settings, values=detection_modes, command=self._on_detection_mode_change)
        self.combo_detection.grid(row=3, column=0, padx=10, pady=(0, 15), sticky="ew")
        
        # Restore saved detection mode
        saved_mode = self.settings.get("detection_mode", "color")
        if saved_mode == "yolo":
            self.combo_detection.set(detection_modes[1])
        else:
            self.combo_detection.set(detection_modes[0])

        # YOLO Model Selection (Dynamic)
        self.lbl_model = ctk.CTkLabel(self.frame_settings, text=f"YOLO 模型 (Model File):", font=Fonts.BODY)
        self.lbl_model.grid(row=4, column=0, padx=10, pady=(10, 0), sticky="w")
        
        self.combo_model = ctk.CTkComboBox(self.frame_settings, values=["Default"], command=self._on_model_change)
        self.combo_model.grid(row=5, column=0, padx=10, pady=(0, 15), sticky="ew")
        self._scan_yolo_models() # Populate models
        
        # Restore saved model
        saved_model = self.settings.get("yolo_model_path", "Default")
        if saved_model in self.combo_model._values:
             self.combo_model.set(saved_model)

        # --- Detection Parameters Section ---
        self.lbl_detect_section = ctk.CTkLabel(self.frame_settings, text="━━ 检测参数 ━━", font=Fonts.SECTION, text_color=Colors.SECTION_HEADER)
        self.lbl_detect_section.grid(row=6, column=0, padx=10, pady=(10, 5), sticky="w")

        thresh_val = self.settings.get("threshold", 150)
        self.lbl_thresh = ctk.CTkLabel(self.frame_settings, text=f"识别阈值 (Threshold): {thresh_val}", font=Fonts.BODY)
        self.lbl_thresh.grid(row=7, column=0, padx=10, pady=(5, 0), sticky="w")

        self.slider_thresh = ctk.CTkSlider(self.frame_settings, from_=0, to=255, command=self.update_params)
        self.slider_thresh.set(thresh_val)
        self.slider_thresh.grid(row=8, column=0, padx=10, pady=(0, 10), sticky="ew")

        # --- Follow Parameters Section ---
        self.lbl_follow_section = ctk.CTkLabel(self.frame_settings, text="━━ 跟随参数 ━━", font=Fonts.SECTION, text_color=Colors.SECTION_HEADER)
        self.lbl_follow_section.grid(row=9, column=0, padx=10, pady=(10, 5), sticky="w")

        # Distance - use saved value
        dist_val = self.settings.get("follow_distance", 150)
        self.lbl_dist = ctk.CTkLabel(self.frame_settings, text=f"跟随距离 (Distance): {dist_val}", font=Fonts.BODY)
        self.lbl_dist.grid(row=10, column=0, padx=10, pady=(5, 0), sticky="w")

        self.slider_dist = ctk.CTkSlider(self.frame_settings, from_=50, to=500, command=self.update_params)
        self.slider_dist.set(dist_val)
        self.slider_dist.grid(row=11, column=0, padx=10, pady=(0, 10), sticky="ew")

        # Smooth Factor - use saved value
        smooth_val = self.settings.get("smooth_factor", 0.15)
        self.lbl_smooth = ctk.CTkLabel(self.frame_settings, text=f"平滑度/灵敏度 (Smooth): {smooth_val}", font=Fonts.BODY)
        self.lbl_smooth.grid(row=12, column=0, padx=10, pady=(5, 0), sticky="w")

        self.slider_smooth = ctk.CTkSlider(self.frame_settings, from_=0.01, to=0.5, command=self.update_params)
        self.slider_smooth.set(smooth_val)
        self.slider_smooth.grid(row=13, column=0, padx=10, pady=(0, 10), sticky="ew")

        # Noise - use saved value
        noise_val = self.settings.get("random_noise", 3000)
        self.lbl_noise = ctk.CTkLabel(self.frame_settings, text=f"随机抖动 (Random): {noise_val}", font=Fonts.BODY)
        self.lbl_noise.grid(row=14, column=0, padx=10, pady=(5, 0), sticky="w")

        self.slider_noise = ctk.CTkSlider(self.frame_settings, from_=0, to=10000, command=self.update_params)
        self.slider_noise.set(noise_val)
        self.slider_noise.grid(row=15, column=0, padx=10, pady=(0, 20), sticky="ew")

        # --- Switches Section ---
        self.lbl_switches_section = ctk.CTkLabel(self.frame_settings, text="━━ 功能开关 ━━", font=Fonts.SECTION, text_color=Colors.SECTION_HEADER)
        self.lbl_switches_section.grid(row=16, column=0, padx=10, pady=(10, 5), sticky="w")

        # Debug Switch - use saved value
        self.switch_debug = ctk.CTkSwitch(self.frame_settings, text="保存调试图片 (Debug Images)", command=self.update_debug, font=Fonts.BODY)
        self.switch_debug.grid(row=17, column=0, padx=10, pady=(0, 10), sticky="w")
        if self.settings.get("debug_enabled", False):
            self.switch_debug.select()

        # Overlay Switch - use saved value
        self.switch_overlay = ctk.CTkSwitch(self.frame_settings, text="开启透视/绘制 (Show Overlay)", command=self.update_overlay, font=Fonts.BODY)
        self.switch_overlay.grid(row=18, column=0, padx=10, pady=(0, 10), sticky="w")
        if self.settings.get("overlay_enabled", False):
            self.switch_overlay.select()

        # Auto-save failures Switch - use saved value
        self.switch_auto_save = ctk.CTkSwitch(self.frame_settings, text="识别丢失时自动截图 (Auto-save Failures)", command=self.update_auto_save, font=Fonts.BODY)
        self.switch_auto_save.grid(row=19, column=0, padx=10, pady=(0, 10), sticky="w")
        if self.settings.get("auto_save_failures", True):
            self.switch_auto_save.select()

        # --- YOLO Training Data Collection ---
        self.lbl_yolo_section = ctk.CTkLabel(self.frame_settings, text="━━ YOLO 训练数据采集 ━━", font=Fonts.SECTION, text_color=Colors.SECTION_HEADER)
        self.lbl_yolo_section.grid(row=20, column=0, padx=10, pady=(15, 5), sticky="w")

        # Timed capture switch
        self.timed_capture_active = False
        self.timed_capture_count = 0
        self.switch_timed_capture = ctk.CTkSwitch(self.frame_settings, text="定时截图 (Timed Capture)", command=self.toggle_timed_capture, font=Fonts.BODY)
        self.switch_timed_capture.grid(row=21, column=0, padx=10, pady=(0, 5), sticky="w")

        # Capture interval slider
        interval_val = self.settings.get("timed_capture_interval", 2.0)
        self.lbl_interval = ctk.CTkLabel(self.frame_settings, text=f"采集间隔 (Interval): {interval_val}s", font=Fonts.BODY)
        self.lbl_interval.grid(row=22, column=0, padx=10, pady=(5, 0), sticky="w")

        self.slider_interval = ctk.CTkSlider(self.frame_settings, from_=0.5, to=10.0, command=self.update_interval)
        self.slider_interval.set(interval_val)
        self.slider_interval.grid(row=23, column=0, padx=10, pady=(0, 5), sticky="ew")

        # Capture count label
        self.lbl_capture_count = ctk.CTkLabel(self.frame_settings, text="已采集: 0 张", font=Fonts.BODY_SMALL, text_color=Colors.TEXT_SECONDARY)
        self.lbl_capture_count.grid(row=24, column=0, padx=10, pady=(0, 10), sticky="w")

        # Manual Capture Button
        self.btn_capture = ctk.CTkButton(self.frame_settings, text="手动截图 (Manual Capture)", command=self.manual_capture, height=35, font=Fonts.BODY, fg_color=Colors.BG_TERTIARY, hover_color=Colors.BORDER_LIGHT)
        self.btn_capture.grid(row=25, column=0, padx=10, pady=(0, 20), sticky="ew")

        # Capture Backend Selection
        self.lbl_capture_backend = ctk.CTkLabel(self.frame_settings, text="截图后端 (Capture Backend):", font=Fonts.BODY)
        self.lbl_capture_backend.grid(row=26, column=0, padx=10, pady=(0, 0), sticky="w")

        self.combo_capture_backend = ctk.CTkComboBox(
            self.frame_settings,
            values=["dxcam", "mss"],
            command=self._on_capture_backend_change,
        )
        self.combo_capture_backend.grid(row=27, column=0, padx=10, pady=(0, 15), sticky="ew")
        saved_capture_backend = self.settings.get("capture_backend", "dxcam")
        if saved_capture_backend not in ("dxcam", "mss"):
            saved_capture_backend = "dxcam"
        self.combo_capture_backend.set(saved_capture_backend)

        # Collect YOLO widgets for conditional visibility
        self._yolo_widgets = [
            self.lbl_model, self.combo_model,
            self.lbl_yolo_section, self.switch_timed_capture,
            self.lbl_interval, self.slider_interval,
            self.lbl_capture_count, self.btn_capture,
        ]
        # Apply initial visibility based on detection mode
        self._update_yolo_widgets_visibility()
        
        # Setup YOLO dataset directory
        self._setup_yolo_dirs()

        # === RIGHT PANEL: Visualization & Log ===
        self.frame_right = ctk.CTkFrame(self)
        self.frame_right.grid(row=0, column=1, padx=(5, 10), pady=10, sticky="nsew")
        self.frame_right.grid_columnconfigure(0, weight=1)
        self.frame_right.grid_rowconfigure(1, weight=3)  # Canvas row - takes most space
        self.frame_right.grid_rowconfigure(3, weight=1)  # Log row - takes less space

        # --- Visualization Canvas ---
        self.lbl_viz_title = ctk.CTkLabel(self.frame_right, text="检测预览 (Detection Preview)", font=Fonts.TITLE_2)
        self.lbl_viz_title.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")
        
        # Canvas for drawing detection results
        self.viz_canvas = ctk.CTkCanvas(self.frame_right, bg=Colors.BG_CANVAS, highlightthickness=0)
        self.viz_canvas.grid(row=1, column=0, padx=10, pady=(5, 10), sticky="nsew")
        self._viz_photo = None  # Keep reference to prevent garbage collection
        
        # Detection info label (below canvas title, right aligned)
        self.lbl_detection_info = ctk.CTkLabel(self.frame_right, text="P1: -- | P2: -- | FPS: --", font=Fonts.MONO, text_color=Colors.TEXT_SECONDARY)
        self.lbl_detection_info.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="e")

        # --- Log TextBox ---
        self.lbl_log_title = ctk.CTkLabel(self.frame_right, text="运行日志 (Log)", font=Fonts.SECTION)
        self.lbl_log_title.grid(row=2, column=0, padx=10, pady=(10, 0), sticky="w")
        
        self.log_textbox = ctk.CTkTextbox(self.frame_right, height=120, font=Fonts.MONO_SMALL, state="disabled")
        self.log_textbox.grid(row=3, column=0, padx=10, pady=(5, 10), sticky="nsew")
        
        # Log buffer
        self._log_lines = []
        self._max_log_lines = 100
        
        # FPS tracking for display
        self._fps_counter = 0
        self._fps_timer = time.time()
        self._current_fps = 0.0

    def _on_detection_update(self, frame, p1_pos, p1_conf, p2_pos, p2_conf, direction, log_msg=None):
        """Callback from FollowerBot with detection data. Called from worker thread."""
        def update_ui():
            try:
                # Update FPS
                self._fps_counter += 1
                if time.time() - self._fps_timer >= 1.0:
                    self._current_fps = self._fps_counter
                    self._fps_counter = 0
                    self._fps_timer = time.time()
                
                # Update detection info label
                p1_str = f"({p1_pos[0]},{p1_pos[1]})" if p1_pos else "--"
                p2_str = f"({p2_pos[0]},{p2_pos[1]})" if p2_pos else "--"
                active_backend = self.bot.get_state().active_capture_backend.upper()
                self.lbl_detection_info.configure(text=f"P1: {p1_str} | P2: {p2_str} | FPS: {self._current_fps:.0f} | CAP: {active_backend}")
                
                # Draw visualization if frame is available
                if frame is not None:
                    self._draw_visualization(frame, p1_pos, p2_pos, direction)
                    
                # Append log if provided
                if log_msg:
                    self._append_log(log_msg)
            except Exception as e:
                logger.warning(f"UI update error: {e}")
        
        # Schedule UI update on main thread
        self.after(0, update_ui)
    
    def _draw_visualization(self, frame, p1_pos, p2_pos, direction):
        """Draw detection results on visualization canvas."""
        try:
            # Get canvas size
            canvas_w = self.viz_canvas.winfo_width()
            canvas_h = self.viz_canvas.winfo_height()
            if canvas_w < 50 or canvas_h < 50:
                return  # Canvas not ready
            
            # Scale frame to fit canvas while maintaining aspect ratio
            frame_h, frame_w = frame.shape[:2]
            scale = min(canvas_w / frame_w, canvas_h / frame_h)
            new_w = int(frame_w * scale)
            new_h = int(frame_h * scale)
            
            # Resize frame
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            
            # Draw detection boxes on frame
            if p1_pos:
                cx, cy = int(p1_pos[0] * scale), int(p1_pos[1] * scale)
                cv2.rectangle(frame_resized, (cx-15, cy-15), (cx+15, cy+15), (255, 0, 255), 2)
                cv2.putText(frame_resized, "P1", (cx-10, cy-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            
            if p2_pos:
                cx, cy = int(p2_pos[0] * scale), int(p2_pos[1] * scale)
                cv2.rectangle(frame_resized, (cx-15, cy-15), (cx+15, cy+15), (255, 165, 0), 2)
                cv2.putText(frame_resized, "P2", (cx-10, cy-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)
                
                # Draw direction arrow
                if direction and (abs(direction[0]) > 100 or abs(direction[1]) > 100):
                    end_x = cx + int(direction[0] * 0.003)
                    end_y = cy - int(direction[1] * 0.003)  # Invert Y
                    cv2.arrowedLine(frame_resized, (cx, cy), (end_x, end_y), (0, 255, 0), 2, tipLength=0.3)
            
            # Convert to PhotoImage
            img_pil = Image.fromarray(frame_resized)
            self._viz_photo = ImageTk.PhotoImage(img_pil)
            
            # Clear and draw on canvas
            self.viz_canvas.delete("all")
            offset_x = (canvas_w - new_w) // 2
            offset_y = (canvas_h - new_h) // 2
            self.viz_canvas.create_image(offset_x, offset_y, anchor="nw", image=self._viz_photo)
        except Exception as e:
            logger.warning(f"Drawing error: {e}")
    
    def _append_log(self, message):
        """Append a message to the log textbox (append-only for performance)."""
        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}] {message}\n"

        self.log_textbox.configure(state="normal")
        self.log_textbox.insert("end", line)

        # Trim from top if over limit
        line_count = int(self.log_textbox.index("end-1c").split(".")[0])
        if line_count > self._max_log_lines:
            self.log_textbox.delete("1.0", f"{line_count - self._max_log_lines}.0")

        self.log_textbox.configure(state="disabled")
        self.log_textbox.see("end")
    
    def _on_log_message(self, message):
        """Callback from FollowerBot for log messages. Thread-safe."""
        self.after(0, lambda: self._append_log(message))

    def _on_gamepad_status_change(self, status, message):
        """Callback for gamepad status changes - update UI."""
        def update_ui():
            status_icons = {
                "connected": ("● 手柄已连接", Colors.SUCCESS),
                "disconnected": ("● 手柄已断开", Colors.ERROR),
                "reconnecting": ("● 手柄重连中...", Colors.WARNING),
                "error": ("● 手柄错误", Colors.ERROR),
            }
            text, color = status_icons.get(status, (f"● {status}", Colors.TEXT_DISABLED))
            self.label_gamepad_status.configure(text=text, text_color=color)
            self._append_log(f"Gamepad: {status} - {message}")
        
        # Schedule UI update on main thread
        self.after(0, update_ui)

    def _on_capture_backend_change(self, choice):
        """Handle capture backend change."""
        backend = str(choice).strip().lower()
        if backend not in ("dxcam", "mss"):
            backend = "dxcam"

        self.bot.set_capture_backend(backend)
        self.settings.set("capture_backend", backend)
        self._append_log(f"截图后端已切换为 {backend}")
        if hasattr(self, "combo_capture_backend") and self.combo_capture_backend.get() != backend:
            self.combo_capture_backend.set(backend)
    
    def _apply_settings_to_bot(self):
        """Apply loaded settings to the bot instance via BotController interface."""
        from bot_state import BotConfig
        config = BotConfig(
            follow_distance=self.settings.get("follow_distance", 150),
            smooth_factor=self.settings.get("smooth_factor", 0.15),
            random_noise=self.settings.get("random_noise", 3000),
            threshold=self.settings.get("threshold", 150),
            override_threshold=self.settings.get("override_threshold", 3000),
            override_cooldown=self.settings.get("override_cooldown", 1.5),
            override_blend=self.settings.get("override_blend", 0.5),
        )
        self.bot.update_config(config=config)
        self.bot.set_debug_enabled(self.settings.get("debug_enabled", False))
        self.bot.set_auto_save_failures(self.settings.get("auto_save_failures", True))
        self.bot.set_overlay_enabled(self.settings.get("overlay_enabled", False))
        self.bot.set_capture_backend(self.settings.get("capture_backend", "dxcam"))
        detection_mode = self.settings.get("detection_mode", "color")
        model_path = None
        if detection_mode == "yolo":
            saved_model = self.settings.get("yolo_model_path", "Default")
            if saved_model and saved_model != "Default":
                model_path = saved_model
        self.bot.set_detection_mode(detection_mode, model_path)
        
    def _on_controller_change(self, choice):
        """Handle controller selection change."""
        try:
            # Format: "0: Name" -> extract index 0
            idx = int(choice.split(":")[0])
            self.settings.set("controller_index", idx)
            self._append_log(f"Selected Controller Index: {idx}")

            # Warn if bot is running
            if self.bot.get_state().running:
                self._append_log("Controller changed while running. Restart bot to apply.")
        except Exception as e:
            self._append_log(f"Error selecting controller: {e}")
    
    def _refresh_gamepad_list(self):
        """Rescan for available gamepads and update the dropdown."""
        self.ctrl_list = GamepadReader.list_gamepads()
        ctrl_names = [f"{i}: {g.name}" for i, g in enumerate(self.ctrl_list)]
        if not ctrl_names:
            ctrl_names = ["未检测到手柄 (No Gamepad)"]
        
        # Update combobox values
        self.combo_ctrl.configure(values=ctrl_names)
        
        # Select first item if available
        if ctrl_names and ":" in ctrl_names[0]:
            self.combo_ctrl.set(ctrl_names[0])
            self._on_controller_change(ctrl_names[0])
        
        self._append_log(f"🔄 手柄列表已刷新，找到 {len(self.ctrl_list)} 个设备")

    def _update_yolo_widgets_visibility(self):
        """Show/hide YOLO-specific widgets based on detection mode."""
        mode = self.settings.get("detection_mode", "color")
        for widget in self._yolo_widgets:
            if mode == "yolo":
                widget.grid()
            else:
                widget.grid_remove()

    def _on_detection_mode_change(self, choice):
        """Handle detection mode change."""
        mode = "color"
        if "YOLO" in choice:
            mode = "yolo"

        self._append_log(f"Switching to {mode} mode...")

        # Determine model path
        model_path = None
        if mode == "yolo":
            selection = self.combo_model.get()
            if selection and selection != "Default":
                model_path = selection

        success = self.bot.set_detection_mode(mode, model_path)

        if success:
            self.settings.set("detection_mode", mode)
            state = self.bot.get_state()
            if mode == "yolo" and not state.yolo_ready:
                self._append_log("YOLO model loading in background...")
        else:
            self._append_log("YOLO unavailable, reverting to Color mode.")
            self.combo_detection.set("颜色检测 (Color)")

        self._update_yolo_widgets_visibility()

    def update_debug(self):
        enabled = bool(self.switch_debug.get())
        self.bot.set_debug_enabled(enabled)
        self.settings.set("debug_enabled", enabled)

    def update_overlay(self):
        enabled = bool(self.switch_overlay.get())
        self.bot.set_overlay_enabled(enabled)
        self.settings.set("overlay_enabled", enabled)

    def update_auto_save(self):
        enabled = bool(self.switch_auto_save.get())
        self.bot.set_auto_save_failures(enabled)
        self.settings.set("auto_save_failures", enabled)
    
    def _setup_yolo_dirs(self):
        """Create YOLO dataset directory structure."""
        self.yolo_base = "yolo_dataset"
        dirs = [
            os.path.join(self.yolo_base, "images", "source"),  # Raw captures go here
            os.path.join(self.yolo_base, "images", "train"),
            os.path.join(self.yolo_base, "images", "val"),
            os.path.join(self.yolo_base, "labels", "train"),
            os.path.join(self.yolo_base, "labels", "val"),
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
            
    def _scan_yolo_models(self):
        """Scan 'runs/' directory for trained YOLO models."""
        models = ["Default"]
        runs_dir = "runs"
        if os.path.exists(runs_dir):
            for item in os.listdir(runs_dir):
                # Look for 'runs/PROJECT_NAME/weights/best.pt'
                weights_path = os.path.join(runs_dir, item, "weights", "best.pt")
                if os.path.exists(weights_path):
                    models.append(weights_path)
        
        self.combo_model.configure(values=models)

    def _on_model_change(self, choice):
        """Handle model file selection change."""
        self.settings.set("yolo_model_path", choice)
        
        # If currently in YOLO mode, trigger reload
        mode = self.settings.get("detection_mode", "color")
        if mode == "yolo":
            self._on_detection_mode_change("YOLO")

    def update_interval(self, value):
        """Update timed capture interval."""
        interval = round(float(value), 1)
        self.lbl_interval.configure(text=f"采集间隔 (Interval): {interval}s")
        self.settings.set("timed_capture_interval", interval)
    
    def toggle_timed_capture(self):
        """Toggle timed capture on/off."""
        self.timed_capture_active = bool(self.switch_timed_capture.get())
        if self.timed_capture_active:
            self._append_log("Timed capture STARTED")
            self._schedule_timed_capture()
        else:
            self._append_log("Timed capture STOPPED")
    
    def _schedule_timed_capture(self):
        """Schedule the next timed capture."""
        if not self.timed_capture_active:
            return
        
        # Perform capture
        self._save_yolo_frame()
        
        # Schedule next capture
        interval_ms = int(self.slider_interval.get() * 1000)
        self.after(interval_ms, self._schedule_timed_capture)
    
    def _save_yolo_frame(self, prefix="auto"):
        """Save a frame to YOLO dataset directory."""
        if not self.bot.get_state().running:
            return

        frame = self.bot.get_last_frame()
        if frame is None:
            return
        
        # Save all captures to source folder (for later labeling/splitting)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"frame_{timestamp}_{self.timed_capture_count:04d}.png"
        filepath = os.path.join(self.yolo_base, "images", "source", filename)
        
        cv2.imwrite(filepath, frame)
        self.timed_capture_count += 1
        
        # Update UI
        self.lbl_capture_count.configure(text=f"已采集: {self.timed_capture_count} 张")
        self._append_log(f"[YOLO] Saved: {filepath} (Total: {self.timed_capture_count})")

    def manual_capture(self):
        """Manually capture and save current screen to YOLO dataset."""
        if not self.bot.get_state().running:
            self._append_log("Bot not running, cannot capture!")
            return

        frame = self.bot.get_last_frame()
        if frame is None:
            self._append_log("No frame available yet!")
            return

        # Save to YOLO dataset source folder
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"manual_{timestamp}_{self.timed_capture_count:04d}.png"
        filepath = os.path.join(self.yolo_base, "images", "source", filename)

        cv2.imwrite(filepath, frame)
        self.timed_capture_count += 1

        # Update UI
        self.lbl_capture_count.configure(text=f"已采集: {self.timed_capture_count} 张")
        self._append_log(f"Saved: {filepath}")

    def toggle_bot(self):
        if not self.bot.get_state().running:
            # Get Controller Index
            selection = self.combo_ctrl.get()
            idx = None
            if ":" in selection:
                try:
                    idx = int(selection.split(":")[0])
                except ValueError:
                    pass

            # Start
            self.bot.start(controller_index=idx)
            self.btn_toggle.configure(text="⏸ 停止", fg_color=Colors.ERROR, hover_color=Colors.ERROR_HOVER)
            self.label_status.configure(text="● 运行中", text_color=Colors.SUCCESS)
        else:
            # Stop
            self.bot.stop()
            self.btn_toggle.configure(text="▶ 启动", fg_color=Colors.SUCCESS, hover_color=Colors.SUCCESS_HOVER)
            self.label_status.configure(text="● 已停止", text_color=Colors.ERROR)

    def update_params(self, value):
        # Get values from sliders
        thresh = int(self.slider_thresh.get())
        dist = int(self.slider_dist.get())
        smooth = round(self.slider_smooth.get(), 2)
        noise = int(self.slider_noise.get())
        
        # Update Labels
        self.lbl_thresh.configure(text=f"识别阈值 (Threshold): {thresh}")
        self.lbl_dist.configure(text=f"跟随距离 (Distance): {dist}")
        self.lbl_smooth.configure(text=f"平滑度/灵敏度 (Smooth): {smooth}")
        self.lbl_noise.configure(text=f"随机抖动 (Random): {noise}")
        
        # Update Bot via BotConfig (consistent with _apply_settings_to_bot)
        from bot_state import BotConfig
        config = BotConfig(
            follow_distance=dist,
            smooth_factor=smooth,
            random_noise=noise,
            threshold=thresh,
            override_threshold=self.settings.get("override_threshold", 3000),
            override_cooldown=self.settings.get("override_cooldown", 1.5),
            override_blend=self.settings.get("override_blend", 0.5),
        )
        self.bot.update_config(config=config)
        
        # Save settings (batch update, single save)
        self.settings.set_many({
            "threshold": thresh,
            "follow_distance": dist,
            "smooth_factor": smooth,
            "random_noise": noise
        })
        
    def on_closing(self):
        # Final save before closing
        self.settings.save()
        self.bot.stop()
        self.destroy()

if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()

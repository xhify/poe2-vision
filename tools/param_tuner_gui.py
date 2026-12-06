"""
Detection Parameter Tuning GUI
Interactive tool to adjust HSV color ranges and thresholds with live preview.
"""
import customtkinter as ctk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import glob
import os

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class ParameterTunerGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("检测参数调整工具 (Detection Parameter Tuner)")
        self.geometry("1200x800")
        
        # State
        self.current_image = None
        self.current_image_path = None
        self.image_list = []
        self.image_index = 0
        self.auto_update_enabled = True
        self.auto_after_id = None
        
        # Load templates
        self.t1 = cv2.imread("template_p1.png", cv2.IMREAD_GRAYSCALE)
        self.t2 = cv2.imread("template_p2.png", cv2.IMREAD_GRAYSCALE)
        if self.t1 is None or self.t2 is None:
            print("WARNING: Templates not found!")
        
        # Build UI
        self._build_ui()
        self._update_label()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        
        # Load initial images
        self._load_image_list()
    
    def _build_ui(self):
        # Main layout: Left (controls) | Right (image)
        self.grid_columnconfigure(0, weight=0)  # Controls
        self.grid_columnconfigure(1, weight=1)  # Image
        self.grid_rowconfigure(0, weight=1)
        
        # === LEFT PANEL: Controls ===
        self.frame_controls = ctk.CTkScrollableFrame(self, width=350)
        self.frame_controls.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        # Input controls
        ctk.CTkLabel(self.frame_controls, text="输入源", font=("Microsoft YaHei", 14, "bold")).pack(pady=(10, 5))

        self.switch_auto_update = ctk.CTkSwitch(
            self.frame_controls,
            text="参数变化自动刷新",
            command=self._set_auto_update_enabled,
        )
        self.switch_auto_update.select()
        self.switch_auto_update.pack(pady=5, padx=10, fill="x")

        self.lbl_auto_status = ctk.CTkLabel(self.frame_controls, text="自动刷新: 开", wraplength=330)
        self.lbl_auto_status.pack(pady=3)
        
        self.btn_load = ctk.CTkButton(self.frame_controls, text="加载图片文件夹", command=self._load_folder)
        self.btn_load.pack(pady=5, padx=10, fill="x")
        
        self.frame_nav = ctk.CTkFrame(self.frame_controls)
        self.frame_nav.pack(pady=5, padx=10, fill="x")
        
        self.btn_prev = ctk.CTkButton(self.frame_nav, text="◀ 上一张", width=100, command=self._prev_image)
        self.btn_prev.pack(side="left", padx=5)
        
        self.lbl_index = ctk.CTkLabel(self.frame_nav, text="0/0")
        self.lbl_index.pack(side="left", expand=True)
        
        self.btn_next = ctk.CTkButton(self.frame_nav, text="下一张 ▶", width=100, command=self._next_image)
        self.btn_next.pack(side="right", padx=5)
        
        self.lbl_filename = ctk.CTkLabel(self.frame_controls, text="未加载图片", wraplength=330)
        self.lbl_filename.pack(pady=5)
        
        # --- P1 Yellow Parameters ---
        ctk.CTkLabel(self.frame_controls, text="P1 黄色参数 (H/S/V)", font=("Microsoft YaHei", 14, "bold")).pack(pady=(20, 5))
        
        self.lbl_p1_h = ctk.CTkLabel(self.frame_controls, text="H: 15-50")
        self.lbl_p1_h.pack()
        self.slider_p1_h_low = ctk.CTkSlider(self.frame_controls, from_=0, to=180, command=lambda v: self._update_label())
        self.slider_p1_h_low.set(24)
        self.slider_p1_h_low.pack(padx=10, fill="x")
        self.slider_p1_h_high = ctk.CTkSlider(self.frame_controls, from_=0, to=180, command=lambda v: self._update_label())
        self.slider_p1_h_high.set(32)
        self.slider_p1_h_high.pack(padx=10, fill="x")
        
        self.lbl_p1_s = ctk.CTkLabel(self.frame_controls, text="S: 40-255")
        self.lbl_p1_s.pack()
        self.slider_p1_s_low = ctk.CTkSlider(self.frame_controls, from_=0, to=255, command=lambda v: self._update_label())
        self.slider_p1_s_low.set(110)
        self.slider_p1_s_low.pack(padx=10, fill="x")
        
        self.lbl_p1_v = ctk.CTkLabel(self.frame_controls, text="V: 80-255")
        self.lbl_p1_v.pack()
        self.slider_p1_v_low = ctk.CTkSlider(self.frame_controls, from_=0, to=255, command=lambda v: self._update_label())
        self.slider_p1_v_low.set(110)
        self.slider_p1_v_low.pack(padx=10, fill="x")
        
        # --- P2 Blue Parameters ---
        ctk.CTkLabel(self.frame_controls, text="P2 蓝色参数 (H/S/V)", font=("Microsoft YaHei", 14, "bold")).pack(pady=(20, 5))
        
        self.lbl_p2_h = ctk.CTkLabel(self.frame_controls, text="H: 80-105")
        self.lbl_p2_h.pack()
        self.slider_p2_h_low = ctk.CTkSlider(self.frame_controls, from_=0, to=180, command=lambda v: self._update_label())
        self.slider_p2_h_low.set(90)
        self.slider_p2_h_low.pack(padx=10, fill="x")
        self.slider_p2_h_high = ctk.CTkSlider(self.frame_controls, from_=0, to=180, command=lambda v: self._update_label())
        self.slider_p2_h_high.set(100)
        self.slider_p2_h_high.pack(padx=10, fill="x")
        
        self.lbl_p2_s = ctk.CTkLabel(self.frame_controls, text="S: 60-255")
        self.lbl_p2_s.pack()
        self.slider_p2_s_low = ctk.CTkSlider(self.frame_controls, from_=0, to=255, command=lambda v: self._update_label())
        self.slider_p2_s_low.set(110)
        self.slider_p2_s_low.pack(padx=10, fill="x")
        
        self.lbl_p2_v = ctk.CTkLabel(self.frame_controls, text="V: 60-255")
        self.lbl_p2_v.pack()
        self.slider_p2_v_low = ctk.CTkSlider(self.frame_controls, from_=0, to=255, command=lambda v: self._update_label())
        self.slider_p2_v_low.set(100)
        self.slider_p2_v_low.pack(padx=10, fill="x")
        
        # --- Detection Settings ---
        ctk.CTkLabel(self.frame_controls, text="检测设置", font=("Microsoft YaHei", 14, "bold")).pack(pady=(20, 5))
        
        self.lbl_threshold = ctk.CTkLabel(self.frame_controls, text="模板阈值: 0.55")
        self.lbl_threshold.pack()
        self.slider_threshold = ctk.CTkSlider(self.frame_controls, from_=0.3, to=0.9, command=lambda v: self._update_label())
        self.slider_threshold.set(0.55)
        self.slider_threshold.pack(padx=10, fill="x")
        
        self.lbl_sat_boost = ctk.CTkLabel(self.frame_controls, text="饱和度增强: 20")
        self.lbl_sat_boost.pack()
        self.slider_sat_boost = ctk.CTkSlider(self.frame_controls, from_=0, to=50, command=lambda v: self._update_label())
        self.slider_sat_boost.set(20)
        self.slider_sat_boost.pack(padx=10, fill="x")
        
        # (4-panel display replaces the view mode selector)
        # Test button
        self.btn_test = ctk.CTkButton(self.frame_controls, text="🔍 运行检测", command=self._run_detection, 
                                       height=40, font=("Microsoft YaHei", 14, "bold"), fg_color="green")
        self.btn_test.pack(pady=20, padx=10, fill="x")
        
        # Results
        self.lbl_result = ctk.CTkLabel(self.frame_controls, text="检测结果: 未运行", wraplength=330)
        self.lbl_result.pack(pady=10)
        
        # Export button
        self.btn_export = ctk.CTkButton(self.frame_controls, text="📋 导出参数代码", command=self._export_params)
        self.btn_export.pack(pady=10, padx=10, fill="x")
        
        # === RIGHT PANEL: 4-Panel Image Display ===
        self.frame_image = ctk.CTkFrame(self)
        self.frame_image.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        self.frame_image.grid_columnconfigure(0, weight=1, uniform="col")
        self.frame_image.grid_columnconfigure(1, weight=1, uniform="col")
        self.frame_image.grid_rowconfigure(0, weight=1, uniform="row")
        self.frame_image.grid_rowconfigure(1, weight=1, uniform="row")
        
        # Common panel size
        panel_width = 400
        panel_height = 300
        
        # Top-left: Original image
        self.frame_orig = ctk.CTkFrame(self.frame_image, width=panel_width, height=panel_height)
        self.frame_orig.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.frame_orig.grid_propagate(False)
        self.frame_orig.grid_columnconfigure(0, weight=1)
        self.frame_orig.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(self.frame_orig, text="原图", font=("Microsoft YaHei", 12, "bold")).grid(row=0, column=0, pady=2)
        self.canvas_orig = ctk.CTkLabel(self.frame_orig, text="")
        self.canvas_orig.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        
        # Top-right: P1 Mask
        self.frame_p1 = ctk.CTkFrame(self.frame_image, width=panel_width, height=panel_height)
        self.frame_p1.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.frame_p1.grid_propagate(False)
        self.frame_p1.grid_columnconfigure(0, weight=1)
        self.frame_p1.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(self.frame_p1, text="P1 颜色掩码 (黄)", font=("Microsoft YaHei", 12, "bold"), text_color="yellow").grid(row=0, column=0, pady=2)
        self.canvas_p1 = ctk.CTkLabel(self.frame_p1, text="运行检测后显示")
        self.canvas_p1.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        
        # Bottom-left: P2 Mask
        self.frame_p2 = ctk.CTkFrame(self.frame_image, width=panel_width, height=panel_height)
        self.frame_p2.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        self.frame_p2.grid_propagate(False)
        self.frame_p2.grid_columnconfigure(0, weight=1)
        self.frame_p2.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(self.frame_p2, text="P2 颜色掩码 (蓝)", font=("Microsoft YaHei", 12, "bold"), text_color="cyan").grid(row=0, column=0, pady=2)
        self.canvas_p2 = ctk.CTkLabel(self.frame_p2, text="运行检测后显示")
        self.canvas_p2.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        
        # Bottom-right: Detection Result
        self.frame_result = ctk.CTkFrame(self.frame_image, width=panel_width, height=panel_height)
        self.frame_result.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")
        self.frame_result.grid_propagate(False)
        self.frame_result.grid_columnconfigure(0, weight=1)
        self.frame_result.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(self.frame_result, text="检测结果", font=("Microsoft YaHei", 12, "bold"), text_color="green").grid(row=0, column=0, pady=2)
        self.canvas_result = ctk.CTkLabel(self.frame_result, text="运行检测后显示")
        self.canvas_result.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        
        # Store masks
        self._last_p1_mask = None
        self._last_p2_mask = None
        self._last_result_img = None
        self._panel_images = {}
        self._resize_after_id = None
        for canvas in (self.canvas_orig, self.canvas_p1, self.canvas_p2, self.canvas_result):
            canvas.bind("<Configure>", self._on_panel_resize)
    
    def _update_label(self):
        """Update all labels with current slider values"""
        self.lbl_p1_h.configure(text=f"H: {int(self.slider_p1_h_low.get())}-{int(self.slider_p1_h_high.get())}")
        self.lbl_p1_s.configure(text=f"S: {int(self.slider_p1_s_low.get())}-255")
        self.lbl_p1_v.configure(text=f"V: {int(self.slider_p1_v_low.get())}-255")
        
        self.lbl_p2_h.configure(text=f"H: {int(self.slider_p2_h_low.get())}-{int(self.slider_p2_h_high.get())}")
        self.lbl_p2_s.configure(text=f"S: {int(self.slider_p2_s_low.get())}-255")
        self.lbl_p2_v.configure(text=f"V: {int(self.slider_p2_v_low.get())}-255")
        
        self.lbl_threshold.configure(text=f"模板阈值: {self.slider_threshold.get():.2f}")
        self.lbl_sat_boost.configure(text=f"饱和度增强: {int(self.slider_sat_boost.get())}")
        self._schedule_auto_detection()

    def _set_auto_update_enabled(self):
        """Enable or disable automatic detection refresh for the loaded image."""
        self.auto_update_enabled = bool(self.switch_auto_update.get())
        status = "开" if self.auto_update_enabled else "关"
        self.lbl_auto_status.configure(text=f"自动刷新: {status}")
        if self.auto_update_enabled:
            self._schedule_auto_detection(delay_ms=0)
        elif self.auto_after_id is not None:
            self.after_cancel(self.auto_after_id)
            self.auto_after_id = None

    def _schedule_auto_detection(self, delay_ms=120):
        """Debounce slider changes and refresh detection on the current image."""
        if not getattr(self, "auto_update_enabled", False):
            return
        if self.current_image is None:
            return
        if self.auto_after_id is not None:
            try:
                self.after_cancel(self.auto_after_id)
            except Exception:
                pass
            self.auto_after_id = None
        self.auto_after_id = self.after(delay_ms, self._run_detection)
    
    def _load_folder(self):
        """Load images from folder"""
        folder = filedialog.askdirectory(initialdir="debug_failures")
        if folder:
            self.image_list = glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg"))
            self.image_list.sort()
            self.image_index = 0
            if self.image_list:
                self._load_current_image()
    
    def _load_image_list(self):
        """Load default images from debug_failures"""
        folder = "debug_failures"
        if os.path.exists(folder):
            self.image_list = glob.glob(os.path.join(folder, "*.png"))
            self.image_list.sort()
            if self.image_list:
                self._load_current_image()

    def _load_current_image(self):
        """Load and display current image"""
        if not self.image_list:
            return
        
        self.current_image_path = self.image_list[self.image_index]
        self.current_image = cv2.imread(self.current_image_path)
        
        # Display in original panel
        self._display_in_panel(self.canvas_orig, self.current_image)
        
        # Clear other panels
        self.canvas_p1.configure(image=None, text="运行检测后显示")
        self.canvas_p2.configure(image=None, text="运行检测后显示")
        self.canvas_result.configure(image=None, text="运行检测后显示")
        for panel in (self.canvas_p1, self.canvas_p2, self.canvas_result):
            self._panel_images.pop(panel, None)
        
        filename = os.path.basename(self.current_image_path)
        self.lbl_filename.configure(text=filename)
        self.lbl_index.configure(text=f"{self.image_index + 1}/{len(self.image_list)}")
        self._schedule_auto_detection(delay_ms=0)
    
    def _display_in_panel(self, panel, img_bgr, scale=None, remember=True):
        """Display image in a specific panel"""
        if img_bgr is None:
            return
        if remember:
            self._panel_images[panel] = img_bgr.copy()
        
        # Initialize image storage if not exists
        if not hasattr(self, '_stored_images'):
            self._stored_images = []
        
        # Resize for display
        h, w = img_bgr.shape[:2]
        if scale is None:
            available_w = max(1, panel.winfo_width() - 12)
            available_h = max(1, panel.winfo_height() - 12)
            if available_w <= 24 or available_h <= 24:
                available_w = max(1, panel.master.winfo_width() - 24)
                available_h = max(1, panel.master.winfo_height() - 44)
            if available_w <= 24 or available_h <= 24:
                available_w, available_h = 420, 300
            scale = min(available_w / max(1, w), available_h / max(1, h), 1.0)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (new_w, new_h))
        
        # Convert to CTkImage
        pil_img = Image.fromarray(img_resized)
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
        
        # Store both references to prevent garbage collection
        self._stored_images.append((pil_img, ctk_img))
        # Keep only last 20 images to prevent memory leak
        if len(self._stored_images) > 20:
            self._stored_images = self._stored_images[-20:]
        
        try:
            panel.configure(image=ctk_img, text="")
        except Exception as e:
            print(f"Image display error: {e}")

    def _on_panel_resize(self, _event=None):
        """Refresh panel images when the window or grid cell changes size."""
        if not getattr(self, "_panel_images", None):
            return
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
        self._resize_after_id = self.after(80, self._refresh_panel_images)

    def _refresh_panel_images(self):
        """Render remembered panel images at the current widget sizes."""
        self._resize_after_id = None
        for panel, img_bgr in list(self._panel_images.items()):
            self._display_in_panel(panel, img_bgr, remember=False)
    
    def _prev_image(self):
        if self.image_list and self.image_index > 0:
            self.image_index -= 1
            self._load_current_image()
    
    def _next_image(self):
        if self.image_list and self.image_index < len(self.image_list) - 1:
            self.image_index += 1
            self._load_current_image()
    
    def _get_params(self):
        """Get current parameters from sliders"""
        return {
            "p1_h_low": int(self.slider_p1_h_low.get()),
            "p1_h_high": int(self.slider_p1_h_high.get()),
            "p1_s_low": int(self.slider_p1_s_low.get()),
            "p1_v_low": int(self.slider_p1_v_low.get()),
            "p2_h_low": int(self.slider_p2_h_low.get()),
            "p2_h_high": int(self.slider_p2_h_high.get()),
            "p2_s_low": int(self.slider_p2_s_low.get()),
            "p2_v_low": int(self.slider_p2_v_low.get()),
            "threshold": self.slider_threshold.get(),
            "sat_boost": int(self.slider_sat_boost.get()),
        }
    
    def _run_detection(self):
        """Run detection on current image with current parameters"""
        self.auto_after_id = None
        if self.current_image is None:
            self.lbl_result.configure(text="请先加载图片!", text_color="red")
            return
        
        params = self._get_params()
        img = self.current_image.copy()
        h, w = img.shape[:2]
        
        # Apply saturation boost
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.add(hsv[:, :, 1], params["sat_boost"])
        
        # Grayscale with CLAHE
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # Build HSV ranges
        p1_lower = np.array([params["p1_h_low"], params["p1_s_low"], params["p1_v_low"]])
        p1_upper = np.array([params["p1_h_high"], 255, 255])
        p2_lower = np.array([params["p2_h_low"], params["p2_s_low"], params["p2_v_low"]])
        p2_upper = np.array([params["p2_h_high"], 255, 255])
        
        # Find P1 candidates
        p1_mask = cv2.inRange(hsv, p1_lower, p1_upper)
        p2_mask = cv2.inRange(hsv, p2_lower, p2_upper)
        
        # Exclusion zone
        exclude_top = int(h * 0.12)
        exclude_left = int(w * 0.30)
        exclude_right = int(w * 0.70)
        p1_mask[0:exclude_top, exclude_left:exclude_right] = 0
        p2_mask[0:exclude_top, exclude_left:exclude_right] = 0
        
        # Clean up
        kernel = np.ones((3, 3), np.uint8)
        p1_mask = cv2.morphologyEx(p1_mask, cv2.MORPH_OPEN, kernel)
        p1_mask = cv2.morphologyEx(p1_mask, cv2.MORPH_CLOSE, kernel)
        p2_mask = cv2.morphologyEx(p2_mask, cv2.MORPH_OPEN, kernel)
        p2_mask = cv2.morphologyEx(p2_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours and verify
        p1_pos, p1_score = self._find_and_verify(gray, p1_mask, self.t1, params["threshold"])
        p2_pos, p2_score = self._find_and_verify(gray, p2_mask, self.t2, params["threshold"])
        
        # Draw results
        result_img = img.copy()
        
        # Draw exclusion zone
        cv2.rectangle(result_img, (exclude_left, 0), (exclude_right, exclude_top), (100, 100, 100), 2)
        
        if p1_pos:
            x, y = p1_pos
            cv2.rectangle(result_img, (x-25, y-25), (x+25, y+25), (0, 255, 255), 3)  # Yellow
            cv2.putText(result_img, f"P1:{p1_score:.2f}", (x-25, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        if p2_pos:
            x, y = p2_pos
            cv2.rectangle(result_img, (x-25, y-25), (x+25, y+25), (255, 128, 0), 3)  # Blue/Orange
            cv2.putText(result_img, f"P2:{p2_score:.2f}", (x-25, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 128, 0), 2)
        
        # Create colored mask images
        p1_mask_colored = cv2.cvtColor(p1_mask, cv2.COLOR_GRAY2BGR)
        p1_mask_colored[:, :, 0] = 0  # Yellow: no blue
        
        p2_mask_colored = cv2.cvtColor(p2_mask, cv2.COLOR_GRAY2BGR)
        p2_mask_colored[:, :, 2] = 0  # Cyan: no red
        
        # Display all 4 panels
        self._display_in_panel(self.canvas_orig, img)
        self._display_in_panel(self.canvas_p1, p1_mask_colored)
        self._display_in_panel(self.canvas_p2, p2_mask_colored)
        self._display_in_panel(self.canvas_result, result_img)
        
        # Update result label
        p1_result = f"P1: {p1_score:.2f}" if p1_pos else "P1: 未检测"
        p2_result = f"P2: {p2_score:.2f}" if p2_pos else "P2: 未检测"
        status = "✓ 成功" if (p1_pos and p2_pos) else ("~ 部分" if (p1_pos or p2_pos) else "✗ 失败")
        
        self.lbl_result.configure(text=f"{status} | {p1_result} | {p2_result}", 
                                  text_color="green" if (p1_pos and p2_pos) else "orange")
    
    def _find_and_verify(self, gray, mask, template, threshold):
        """Find candidates and verify with template"""
        if template is None:
            return None, 0.0
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        t_h, t_w = template.shape[:2]
        img_h, img_w = gray.shape[:2]
        
        best_pos = None
        best_score = 0.0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 30 <= area <= 3000:
                x, y, w, h = cv2.boundingRect(contour)
                cx = x + w // 2
                cy = y + h // 2
                
                # Extract patch
                x1 = max(0, cx - 50)
                y1 = max(0, cy - 50)
                x2 = min(img_w, cx + 50)
                y2 = min(img_h, cy + 50)
                
                if (x2 - x1) < t_w or (y2 - y1) < t_h:
                    continue
                
                patch = gray[y1:y2, x1:x2]
                result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                
                if max_val > best_score and max_val >= threshold:
                    best_score = max_val
                    best_pos = (x1 + max_loc[0] + t_w // 2, y1 + max_loc[1] + t_h // 2)
        
        return best_pos, best_score
    
    def _export_params(self):
        """Export current parameters as code"""
        params = self._get_params()
        code = f"""# 将以下代码复制到 color_detector.py

P1_HSV_LOWER = np.array([{params['p1_h_low']}, {params['p1_s_low']}, {params['p1_v_low']}])
P1_HSV_UPPER = np.array([{params['p1_h_high']}, 255, 255])

P2_HSV_LOWER = np.array([{params['p2_h_low']}, {params['p2_s_low']}, {params['p2_v_low']}])
P2_HSV_UPPER = np.array([{params['p2_h_high']}, 255, 255])

# 在 detect_hybrid 函数中:
hsv[:, :, 1] = cv2.add(hsv[:, :, 1], {params['sat_boost']})  # 饱和度增强

# 在 auto_follow.py 中:
threshold={params['threshold']:.2f}
"""
        print("\n" + "=" * 50)
        print(code)
        print("=" * 50 + "\n")
        
        # Copy to clipboard
        self.clipboard_clear()
        self.clipboard_append(code)
        self.lbl_result.configure(text="参数代码已复制到剪贴板!", text_color="green")

    def _on_close(self):
        """Cancel pending image refresh before closing."""
        if self.auto_after_id is not None:
            try:
                self.after_cancel(self.auto_after_id)
            except Exception:
                pass
            self.auto_after_id = None
        self.destroy()


if __name__ == "__main__":
    app = ParameterTunerGUI()
    app.mainloop()

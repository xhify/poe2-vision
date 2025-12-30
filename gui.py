import customtkinter as ctk
import threading
import time
from auto_follow import FollowerBot
from gamepad_reader import GamepadReader

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("PoE 2 自动跟随助手")
        self.geometry("400x650") # Taller window
        self.resizable(False, False)

        # Initialize Bot
        self.bot = FollowerBot()
        
        # --- UI Layout ---
        self.grid_columnconfigure(0, weight=1)

        # Title
        self.label_title = ctk.CTkLabel(self, text="P2 自动跟随助手", font=("Microsoft YaHei", 24, "bold"))
        self.label_title.grid(row=0, column=0, padx=20, pady=(20, 10))

        # Status
        self.label_status = ctk.CTkLabel(self, text="状态: 已停止", text_color="red", font=("Microsoft YaHei", 16))
        self.label_status.grid(row=1, column=0, padx=20, pady=(0, 20))

        # Start/Stop Button
        self.btn_toggle = ctk.CTkButton(self, text="启动 / Start", command=self.toggle_bot, height=50, font=("Microsoft YaHei", 16, "bold"), fg_color="green", hover_color="darkgreen")
        self.btn_toggle.grid(row=2, column=0, padx=40, pady=10, sticky="ew")

        # --- Settings Frame ---
        self.frame_settings = ctk.CTkFrame(self)
        self.frame_settings.grid(row=3, column=0, padx=20, pady=20, sticky="ew")
        self.frame_settings.grid_columnconfigure(0, weight=1)

        # Controller Selection
        self.lbl_ctrl = ctk.CTkLabel(self.frame_settings, text=f"监听手柄 (Input Controller):", font=("Microsoft YaHei", 12))
        self.lbl_ctrl.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")
        
        self.ctrl_list = GamepadReader.list_gamepads()
        ctrl_names = [f"{i}: {g.name}" for i, g in enumerate(self.ctrl_list)]
        if not ctrl_names:
            ctrl_names = ["未检测到手柄 (No Gamepad)"]
            
        self.combo_ctrl = ctk.CTkComboBox(self.frame_settings, values=ctrl_names)
        self.combo_ctrl.grid(row=1, column=0, padx=10, pady=(0, 15), sticky="ew")
        self.combo_ctrl.set(ctrl_names[0]) # Start with first

        # Threshold
        self.lbl_thresh = ctk.CTkLabel(self.frame_settings, text=f"识别阈值 (Threshold): {self.bot.threshold_val}", font=("Microsoft YaHei", 12))
        self.lbl_thresh.grid(row=2, column=0, padx=10, pady=(10, 0), sticky="w")
        
        self.slider_thresh = ctk.CTkSlider(self.frame_settings, from_=0, to=255, command=self.update_params)
        self.slider_thresh.set(self.bot.threshold_val)
        self.slider_thresh.grid(row=3, column=0, padx=10, pady=(0, 10), sticky="ew")

        # Distance
        self.lbl_dist = ctk.CTkLabel(self.frame_settings, text=f"跟随距离 (Distance): {self.bot.follow_distance}", font=("Microsoft YaHei", 12))
        self.lbl_dist.grid(row=4, column=0, padx=10, pady=(10, 0), sticky="w")
        
        self.slider_dist = ctk.CTkSlider(self.frame_settings, from_=50, to=500, command=self.update_params)
        self.slider_dist.set(self.bot.follow_distance)
        self.slider_dist.grid(row=5, column=0, padx=10, pady=(0, 10), sticky="ew")

        # Smooth Factor
        self.lbl_smooth = ctk.CTkLabel(self.frame_settings, text=f"平滑度/灵敏度 (Smooth): {self.bot.smooth_factor}", font=("Microsoft YaHei", 12))
        self.lbl_smooth.grid(row=6, column=0, padx=10, pady=(10, 0), sticky="w")
        
        self.slider_smooth = ctk.CTkSlider(self.frame_settings, from_=0.01, to=0.5, command=self.update_params)
        self.slider_smooth.set(self.bot.smooth_factor)
        self.slider_smooth.grid(row=7, column=0, padx=10, pady=(0, 10), sticky="ew")
        
        # Noise
        self.lbl_noise = ctk.CTkLabel(self.frame_settings, text=f"随机抖动 (Random): {self.bot.random_noise}", font=("Microsoft YaHei", 12))
        self.lbl_noise.grid(row=8, column=0, padx=10, pady=(10, 0), sticky="w")
        
        self.slider_noise = ctk.CTkSlider(self.frame_settings, from_=0, to=10000, command=self.update_params)
        self.slider_noise.set(self.bot.random_noise)
        self.slider_noise.grid(row=9, column=0, padx=10, pady=(0, 20), sticky="ew")

        # Debug Switch
        self.switch_debug = ctk.CTkSwitch(self.frame_settings, text="保存调试图片 (Debug Images)", command=self.update_debug, font=("Microsoft YaHei", 12))
        self.switch_debug.grid(row=10, column=0, padx=10, pady=(0, 10), sticky="w")
        
        # Overlay Switch
        self.switch_overlay = ctk.CTkSwitch(self.frame_settings, text="开启透视/绘制 (Show Overlay)", command=self.update_overlay, font=("Microsoft YaHei", 12))
        self.switch_overlay.grid(row=11, column=0, padx=10, pady=(0, 20), sticky="w")

    def update_debug(self):
        self.bot.update_debug(self.switch_debug.get())

    def update_overlay(self):
        self.bot.update_overlay_setting(self.switch_overlay.get())

    def toggle_bot(self):
        if not self.bot.running:
            # Get Controller Index
            selection = self.combo_ctrl.get()
            idx = None
            if ":" in selection:
                try:
                    idx = int(selection.split(":")[0])
                except:
                    pass
            
            # Start
            self.bot.start(controller_index=idx)
            self.btn_toggle.configure(text="停止 / Stop", fg_color="red", hover_color="darkred")
            self.label_status.configure(text="状态: 运行中 (Running)", text_color="green")
        else:
            # Stop
            self.bot.stop()
            self.btn_toggle.configure(text="启动 / Start", fg_color="green", hover_color="darkgreen")
            self.label_status.configure(text="状态: 已停止", text_color="red")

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
        
        # Update Bot
        self.bot.update_config(distance=dist, smooth=smooth, noise=noise, threshold=thresh)

    def update_debug(self):
        enabled = bool(self.switch_debug.get())
        self.bot.update_debug(enabled)
        
    def on_closing(self):
        self.bot.stop()
        self.destroy()

if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()

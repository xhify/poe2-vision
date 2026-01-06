import tkinter as tk
import threading
import queue
import time
import win32api
import win32con
import win32gui

class GameOverlay:
    def __init__(self, geometry=None):
        self.root = None
        self.canvas = None
        self.running = False
        self.queue = queue.Queue()
        self.geometry = geometry # "WxH+X+Y" string or None
        self.thread = None
        
        # State
        self.p1_pos = None
        self.p2_pos = None
        self.vector = (0, 0)
        self.status_text = ""

    def start(self):
        if self.running: return
        self.running = True
        self.thread = threading.Thread(target=self._run_tk_thread, daemon=True)
        self.thread.start()

    def stop(self):
        # Just set flag, _animate will handle the rest
        self.running = False

    def update_state(self, p1, p2, vec, status=""):
        # Put data in queue for the UI thread to consume
        try:
            # Empty queue first to drop old frames if lagging
            while not self.queue.empty():
                self.queue.get_nowait()
        except:
            pass
        self.queue.put((p1, p2, vec, status))

    def _run_tk_thread(self):
        self.root = tk.Tk()
        self.root.title("PoE2 Follower Overlay")
        
        # Make it transparent and click-through
        self.root.attributes("-alpha", 0.7) # Slight transparency for lines
        self.root.attributes("-transparentcolor", "black") # Black becomes fully transparent
        self.root.attributes("-topmost", True)
        self.root.overrideredirect(True) # No borders/title bar

        # Set geometry (default to full screen primary or match game)
        # Ideally this should match the game window rect
        if self.geometry:
            self.root.geometry(self.geometry)
        else:
            w = self.root.winfo_screenwidth()
            h = self.root.winfo_screenheight()
            self.root.geometry(f"{w}x{h}+0+0")
            
        # FORCE Topmost using win32 API (Stronger than tkinter attribute)
        self.root.update()
        hwnd = win32gui.GetParent(self.root.winfo_id())
        win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                              win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE)
                              
        # Make click-through (Windows specific)
        self.canvas = tk.Canvas(self.root, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        # Make click-through (Windows specific)
        hwnd = win32gui.GetParent(self.root.winfo_id())
        ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, ex_style | win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT)

        self._animate()
        try:
            self.root.mainloop()
        except:
            pass
        finally:
            # Clean destroy after mainloop exits
            try:
                self.root.destroy()
            except:
                pass

    def _animate(self):
        if not self.running:
            # Stop the mainloop from within its own thread
            self.root.quit()
            return

        try:
            data = self.queue.get_nowait()
            self.p1_pos = data[0]
            self.p2_pos = data[1]
            self.vector = data[2] # (x, y) relative force
            self.status_text = data[3]
            
            # Debug: Print what we got
            # if self.p1_pos or self.p2_pos:
            #     print(f"[Overlay] Recv: P1={self.p1_pos} P2={self.p2_pos} Status={self.status_text}")
        except queue.Empty:
            pass

        self.canvas.delete("all")
        
        # Static Test Circle to prove shape rendering (Red Circle at 200, 200)
        # self.canvas.create_oval(180, 180, 220, 220, outline="red", width=3)
        # self.canvas.create_text(200, 240, text="TEST SHAPE", fill="red", font=("Arial", 10))

        # Debug Border (To see if window is aligned)
        # self.canvas.create_rectangle(10, 10, self.root.winfo_width()-10, self.root.winfo_height()-10, outline="magenta", width=5)
        self.canvas.create_text(50, 20, text="OVERLAY ACTIVE", fill="magenta", font=("Arial", 10), anchor="w")

        # Draw P1 (Magenta/Pink Box - avoids yellow detection range)
        if self.p1_pos:
            x, y = self.p1_pos
            self.canvas.create_rectangle(x-20, y-20, x+20, y+20, outline="#FF00FF", width=2)  # Magenta
            self.canvas.create_text(x, y-30, text="P1", fill="#FF00FF", font=("Arial", 12, "bold"))

        # Draw P2 (Orange Box - avoids blue detection range)
        if self.p2_pos:
            x, y = self.p2_pos
            self.canvas.create_rectangle(x-20, y-20, x+20, y+20, outline="#FF8800", width=2)  # Orange
            self.canvas.create_text(x, y-30, text="P2", fill="#FF8800", font=("Arial", 12, "bold"))

            # Draw Vector Line (White - neutral color)
            vx, vy = self.vector
            if abs(vx) > 0 or abs(vy) > 0:
                # Scale vector for visibility (e.g. max joy ~32000 -> 100px)
                scale = 0.005 
                end_x = x + (vx * scale)
                end_y = y - (vy * scale) # Invert Y for screen coords
                self.canvas.create_line(x, y, end_x, end_y, fill="#FFFFFF", width=3, arrow=tk.LAST)  # White

        # Draw Status
        if self.status_text:
            color = "red" if "OVERRIDE" in self.status_text else "white"
            self.canvas.create_text(100, 50, text=self.status_text, fill=color, font=("Arial", 16, "bold"), anchor="w")

        # Schedule next frame (30 FPS is enough for overlay)
        self.root.after(33, self._animate)

if __name__ == "__main__":
    # Test
    o = GameOverlay("800x600+100+100")
    o.start()
    time.sleep(1)
    for i in range(100):
        o.update_state((200+i, 200), (400, 400), (10000, 0), "TEST")
        time.sleep(0.05)
    o.stop()

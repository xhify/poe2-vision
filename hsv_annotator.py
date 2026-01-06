"""
HSV Range Calculator from User Annotations
1. Display image
2. User clicks to mark P1 (yellow) and P2 (blue) positions
3. Script samples HSV values at marked positions
4. Calculates optimal HSV range that covers all marked points
"""
import cv2
import numpy as np
import glob
import os
import json

class HSVAnnotator:
    def __init__(self):
        self.p1_points = []  # (image_path, x, y, hsv_values)
        self.p2_points = []
        self.current_mode = "p1"  # "p1" or "p2"
        self.current_image = None
        self.current_path = None
        self.window_name = "HSV Annotator - Left:P1 Right:P2 Space:Next Q:Finish"
        
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks"""
        if self.current_image is None:
            return
            
        if event == cv2.EVENT_LBUTTONDOWN:
            # Left click = mark P1
            self._sample_point(x, y, "p1")
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right click = mark P2
            self._sample_point(x, y, "p2")
    
    def _sample_point(self, x, y, marker_type):
        """Sample HSV at clicked point"""
        # Get HSV values in a small region around the click
        hsv = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2HSV)
        
        # Sample 5x5 region
        h, w = hsv.shape[:2]
        x1, y1 = max(0, x-2), max(0, y-2)
        x2, y2 = min(w, x+3), min(h, y+3)
        
        region = hsv[y1:y2, x1:x2]
        h_vals = region[:, :, 0].flatten()
        s_vals = region[:, :, 1].flatten()
        v_vals = region[:, :, 2].flatten()
        
        point_data = {
            "path": self.current_path,
            "x": x, "y": y,
            "h_mean": float(np.mean(h_vals)),
            "h_min": float(np.min(h_vals)),
            "h_max": float(np.max(h_vals)),
            "s_mean": float(np.mean(s_vals)),
            "s_min": float(np.min(s_vals)),
            "s_max": float(np.max(s_vals)),
            "v_mean": float(np.mean(v_vals)),
            "v_min": float(np.min(v_vals)),
            "v_max": float(np.max(v_vals)),
        }
        
        if marker_type == "p1":
            self.p1_points.append(point_data)
            color = (0, 255, 255)  # Yellow
            label = f"P1 H:{point_data['h_mean']:.0f}"
        else:
            self.p2_points.append(point_data)
            color = (255, 255, 0)  # Cyan
            label = f"P2 H:{point_data['h_mean']:.0f}"
        
        # Draw marker on display
        cv2.circle(self.display_image, (x, y), 10, color, 2)
        cv2.putText(self.display_image, label, (x+15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.imshow(self.window_name, self.display_image)
        
        print(f"  Marked {marker_type.upper()} at ({x},{y}) - H:{point_data['h_mean']:.0f} S:{point_data['s_mean']:.0f} V:{point_data['v_mean']:.0f}")
    
    def annotate(self, folder="debug_failures"):
        """Run annotation on images"""
        print("=" * 70)
        print("  HSV Range Calculator")
        print("=" * 70)
        print("\n  Instructions:")
        print("    Left Click  = Mark P1 (yellow arrow)")
        print("    Right Click = Mark P2 (blue arrow)")
        print("    Space       = Next image")
        print("    Q           = Finish and calculate")
        print("-" * 70)
        
        # Load images
        images = sorted(glob.glob(os.path.join(folder, "*.png")))
        if not images:
            print(f"No images found in {folder}/")
            return
        
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        for i, img_path in enumerate(images):
            self.current_path = img_path
            self.current_image = cv2.imread(img_path)
            if self.current_image is None:
                continue
            
            # Scale for display
            h, w = self.current_image.shape[:2]
            scale = min(1200/w, 800/h, 1.0)
            if scale < 1.0:
                new_w, new_h = int(w*scale), int(h*scale)
                self.current_image = cv2.resize(self.current_image, (new_w, new_h))
            
            self.display_image = self.current_image.copy()
            
            # Add filename
            filename = os.path.basename(img_path)
            cv2.putText(self.display_image, f"[{i+1}/{len(images)}] {filename}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            print(f"\n  Image {i+1}/{len(images)}: {filename}")
            cv2.imshow(self.window_name, self.display_image)
            
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord(' '):  # Space = next
                    break
                elif key == ord('q') or key == ord('Q'):  # Q = finish
                    cv2.destroyAllWindows()
                    self._calculate_ranges()
                    return
        
        cv2.destroyAllWindows()
        self._calculate_ranges()
    
    def _calculate_ranges(self):
        """Calculate optimal HSV ranges from annotated points"""
        print("\n" + "=" * 70)
        print("  CALCULATING OPTIMAL PARAMETERS")
        print("=" * 70)
        
        if not self.p1_points and not self.p2_points:
            print("  No points annotated!")
            return
        
        # Calculate P1 range
        if self.p1_points:
            p1_h = [p["h_mean"] for p in self.p1_points]
            p1_s = [p["s_mean"] for p in self.p1_points]
            p1_v = [p["v_mean"] for p in self.p1_points]
            
            # Use percentile to exclude outliers
            p1_h_low = max(0, int(np.percentile(p1_h, 5) - 5))
            p1_h_high = min(180, int(np.percentile(p1_h, 95) + 5))
            p1_s_low = max(0, int(np.percentile(p1_s, 5) - 20))
            p1_v_low = max(0, int(np.percentile(p1_v, 5) - 20))
            
            print(f"\n  P1 (Yellow) - {len(self.p1_points)} samples:")
            print(f"    H range: {min(p1_h):.0f} - {max(p1_h):.0f} (mean: {np.mean(p1_h):.0f})")
            print(f"    S range: {min(p1_s):.0f} - {max(p1_s):.0f} (mean: {np.mean(p1_s):.0f})")
            print(f"    V range: {min(p1_v):.0f} - {max(p1_v):.0f} (mean: {np.mean(p1_v):.0f})")
            print(f"    Recommended: H[{p1_h_low}-{p1_h_high}] S[{p1_s_low}-255] V[{p1_v_low}-255]")
        
        # Calculate P2 range
        if self.p2_points:
            p2_h = [p["h_mean"] for p in self.p2_points]
            p2_s = [p["s_mean"] for p in self.p2_points]
            p2_v = [p["v_mean"] for p in self.p2_points]
            
            p2_h_low = max(0, int(np.percentile(p2_h, 5) - 5))
            p2_h_high = min(180, int(np.percentile(p2_h, 95) + 5))
            p2_s_low = max(0, int(np.percentile(p2_s, 5) - 20))
            p2_v_low = max(0, int(np.percentile(p2_v, 5) - 20))
            
            print(f"\n  P2 (Blue) - {len(self.p2_points)} samples:")
            print(f"    H range: {min(p2_h):.0f} - {max(p2_h):.0f} (mean: {np.mean(p2_h):.0f})")
            print(f"    S range: {min(p2_s):.0f} - {max(p2_s):.0f} (mean: {np.mean(p2_s):.0f})")
            print(f"    V range: {min(p2_v):.0f} - {max(p2_v):.0f} (mean: {np.mean(p2_v):.0f})")
            print(f"    Recommended: H[{p2_h_low}-{p2_h_high}] S[{p2_s_low}-255] V[{p2_v_low}-255]")
        
        # Generate code
        print("\n" + "-" * 70)
        print("  Copy to color_detector.py:")
        print("-" * 70)
        
        if self.p1_points:
            print(f"P1_HSV_LOWER = np.array([{p1_h_low}, {p1_s_low}, {p1_v_low}])")
            print(f"P1_HSV_UPPER = np.array([{p1_h_high}, 255, 255])")
        
        if self.p2_points:
            print(f"P2_HSV_LOWER = np.array([{p2_h_low}, {p2_s_low}, {p2_v_low}])")
            print(f"P2_HSV_UPPER = np.array([{p2_h_high}, 255, 255])")
        
        print("-" * 70)
        
        # Save annotations
        data = {"p1": self.p1_points, "p2": self.p2_points}
        with open("hsv_annotations.json", "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n  Annotations saved to hsv_annotations.json")
        print("=" * 70)


if __name__ == "__main__":
    annotator = HSVAnnotator()
    annotator.annotate("debug_failures")

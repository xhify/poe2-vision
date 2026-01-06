"""
GPU-accelerated template matching using PyTorch.
Falls back to OpenCV CPU if CUDA is not available.
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2

# Check CUDA availability at module load
CUDA_AVAILABLE = torch.cuda.is_available()
if CUDA_AVAILABLE:
    DEVICE = torch.device("cuda")
    print(f"[GPU] Using CUDA: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    print("[GPU] CUDA not available, using CPU")


class GPUTemplateMatcher:
    """GPU-accelerated template matching using PyTorch conv2d."""
    
    def __init__(self):
        self.templates = {}  # name -> (template_tensor, h, w)
        
    def add_template(self, name: str, template: np.ndarray):
        """Add a template for matching. Template should be grayscale."""
        if len(template.shape) == 3:
            template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            
        h, w = template.shape
        
        # Normalize template for NCC
        template = template.astype(np.float32)
        template = (template - template.mean()) / (template.std() + 1e-8)
        
        # Convert to tensor [1, 1, H, W] for conv2d
        t = torch.from_numpy(template).float().unsqueeze(0).unsqueeze(0)
        t = t.to(DEVICE)
        
        self.templates[name] = (t, h, w)
        print(f"[GPU] Template '{name}' loaded: {w}x{h}")
        
    def match(self, image: np.ndarray, template_name: str, threshold: float = 0.8):
        """
        Find template in image using GPU-accelerated normalized cross-correlation.
        
        Returns: (position, score) or (None, score) if not found
        """
        if template_name not in self.templates:
            return None, 0.0
            
        template, t_h, t_w = self.templates[template_name]
        
        # Prepare image
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
        # Normalize image
        image = image.astype(np.float32)
        img_mean = image.mean()
        img_std = image.std() + 1e-8
        image = (image - img_mean) / img_std
        
        # Convert to tensor [1, 1, H, W]
        img_tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
        img_tensor = img_tensor.to(DEVICE)
        
        # Perform convolution (this is the template matching operation)
        with torch.no_grad():
            result = F.conv2d(img_tensor, template, padding='valid')
            
            # Normalize by template size for proper NCC
            result = result / (t_h * t_w)
            
            # Find max
            max_val = result.max().item()
            
            if max_val >= threshold:
                # Get position of max
                flat_idx = result.argmax().item()
                result_h, result_w = result.shape[2], result.shape[3]
                y = flat_idx // result_w
                x = flat_idx % result_w
                
                # Convert to center position
                center_x = x + t_w // 2
                center_y = y + t_h // 2
                
                return (center_x, center_y), max_val
            else:
                return None, max_val
                
    def match_all(self, image: np.ndarray, threshold: float = 0.8):
        """Match all templates and return results dict."""
        results = {}
        for name in self.templates:
            pos, score = self.match(image, name, threshold)
            results[name] = {'pos': pos, 'score': score}
        return results


# Singleton instance
_matcher = None

def get_matcher():
    global _matcher
    if _matcher is None:
        _matcher = GPUTemplateMatcher()
    return _matcher


def gpu_template_match(image: np.ndarray, template: np.ndarray, threshold: float = 0.8):
    """
    Simple function for one-off template matching.
    For repeated matching, use GPUTemplateMatcher class.
    """
    if not CUDA_AVAILABLE:
        # Fall back to OpenCV
        result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val >= threshold:
            h, w = template.shape[:2]
            center = (max_loc[0] + w // 2, max_loc[1] + h // 2)
            return center, max_val
        return None, max_val
    
    # GPU path
    matcher = GPUTemplateMatcher()
    matcher.add_template("temp", template)
    return matcher.match(image, "temp", threshold)

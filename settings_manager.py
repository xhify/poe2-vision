"""
Settings persistence manager for PoE 2 Auto-Follow Assistant.
Saves and loads configuration to/from JSON file.
"""
import json
import os
import threading
from typing import Any, Dict, Optional

# Default settings
DEFAULT_SETTINGS = {
    # Detection
    "threshold": 150,
    
    # Follow behavior
    "follow_distance": 150,
    "smooth_factor": 0.15,
    "random_noise": 3000,
    
    # Manual override
    "override_threshold": 3000,
    "override_cooldown": 1.5,
    "override_blend": 0.5,
    
    # UI state
    "controller_index": 0,
    "capture_backend": "dxcam",
    "capture_target": "auto",
    "overlay_enabled": False,
    "debug_enabled": False,
    "auto_save_failures": True,  # Auto-save screenshots when detection fails
}


class SettingsManager:
    """Manages saving and loading settings to JSON file."""
    
    def __init__(self, filepath: str = "settings.json"):
        self.filepath = filepath
        self._settings: Dict[str, Any] = DEFAULT_SETTINGS.copy()
        self._save_timer: threading.Timer = None
        self._save_delay = 0.5  # Debounce: coalesce writes within 500ms
        self._timer_lock = threading.Lock()  # Protects _save_timer access
        self._load()
    
    def _load(self) -> None:
        """Load settings from file, using defaults for missing keys."""
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    # Merge with defaults (loaded values override defaults)
                    self._settings = {**DEFAULT_SETTINGS, **loaded}
                    print(f"[Settings] Loaded from {self.filepath}")
            except Exception as e:
                print(f"[Settings] Failed to load: {e}, using defaults")
                self._settings = DEFAULT_SETTINGS.copy()
        else:
            print(f"[Settings] No settings file found, using defaults")
            self._settings = DEFAULT_SETTINGS.copy()
    
    def save(self) -> bool:
        """Save current settings to file."""
        try:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                json.dump(self._settings, f, indent=2, ensure_ascii=False)
            print(f"[Settings] Saved to {self.filepath}")
            return True
        except Exception as e:
            print(f"[Settings] Failed to save: {e}")
            return False
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a setting value."""
        return self._settings.get(key, default if default is not None else DEFAULT_SETTINGS.get(key))
    
    def _save_debounced(self) -> None:
        """Schedule a debounced save — coalesces rapid writes into one disk I/O."""
        with self._timer_lock:
            if self._save_timer is not None:
                self._save_timer.cancel()
            self._save_timer = threading.Timer(self._save_delay, self.save)
            self._save_timer.daemon = True
            self._save_timer.start()

    def set(self, key: str, value: Any, auto_save: bool = True) -> None:
        """Set a setting value and optionally save (debounced)."""
        self._settings[key] = value
        if auto_save:
            self._save_debounced()

    def set_many(self, settings: Dict[str, Any], auto_save: bool = True) -> None:
        """Set multiple settings at once (debounced)."""
        self._settings.update(settings)
        if auto_save:
            self._save_debounced()
    
    def get_all(self) -> Dict[str, Any]:
        """Get all current settings."""
        return self._settings.copy()
    
    def reset_to_defaults(self) -> None:
        """Reset all settings to defaults and save."""
        self._settings = DEFAULT_SETTINGS.copy()
        self.save()


# Singleton instance for easy import
_instance: Optional[SettingsManager] = None

def get_settings() -> SettingsManager:
    """Get the global settings manager instance."""
    global _instance
    if _instance is None:
        _instance = SettingsManager()
    return _instance

"""
Advanced Virtual Gamepad Connection Monitor

Features:
- Real-time connection status monitoring
- Automatic reconnection with configurable retry
- Windows device change event detection via WMI
- Callback-based notification system
- Comprehensive logging

Usage:
    python gamepad_monitor.py
"""

import vgamepad as vg
import time
import threading
import logging
from datetime import datetime
from typing import Callable, Optional
from dataclasses import dataclass
from enum import Enum

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class GamepadStatus(Enum):
    """Gamepad connection status enumeration."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


@dataclass
class GamepadEvent:
    """Event data for gamepad status changes."""
    status: GamepadStatus
    timestamp: datetime
    message: str
    error: Optional[Exception] = None


class VirtualGamepadMonitor:
    """
    Advanced virtual gamepad monitor with connection management.
    
    Example usage:
        def on_status_change(event):
            print(f"Status: {event.status.value} - {event.message}")
        
        monitor = VirtualGamepadMonitor()
        monitor.add_status_callback(on_status_change)
        monitor.start()
    """
    
    def __init__(
        self,
        auto_reconnect: bool = True,
        reconnect_delay: float = 2.0,
        max_reconnect_attempts: int = 10,
        health_check_interval: float = 1.0,
        anti_disconnect_enabled: bool = True,
        anti_disconnect_interval: float = 0.5
    ):
        """
        Initialize the gamepad monitor.
        
        Args:
            auto_reconnect: Enable automatic reconnection on disconnect.
            reconnect_delay: Delay between reconnection attempts (seconds).
            max_reconnect_attempts: Maximum number of reconnection attempts (0 = infinite).
            health_check_interval: Interval for connection health checks (seconds).
            anti_disconnect_enabled: Enable anti-disconnect mechanism.
            anti_disconnect_interval: Interval for anti-disconnect pulses (seconds).
        """
        self.auto_reconnect = auto_reconnect
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_attempts = max_reconnect_attempts
        self.health_check_interval = health_check_interval
        self.anti_disconnect_enabled = anti_disconnect_enabled
        self.anti_disconnect_interval = anti_disconnect_interval
        
        self._gamepad: Optional[vg.VX360Gamepad] = None
        self._status = GamepadStatus.DISCONNECTED
        self._running = False
        self._lock = threading.RLock()
        self._status_callbacks: list[Callable[[GamepadEvent], None]] = []
        self._connection_time: Optional[datetime] = None
        self._reconnect_count = 0
        
        # Threads
        self._health_thread: Optional[threading.Thread] = None
        self._anti_disconnect_thread: Optional[threading.Thread] = None
        self._wmi_thread: Optional[threading.Thread] = None
        
    @property
    def status(self) -> GamepadStatus:
        """Get current gamepad status."""
        with self._lock:
            return self._status
    
    @property
    def is_connected(self) -> bool:
        """Check if gamepad is connected."""
        return self.status == GamepadStatus.CONNECTED
    
    @property
    def gamepad(self) -> Optional[vg.VX360Gamepad]:
        """Get the underlying gamepad instance (None if disconnected)."""
        with self._lock:
            return self._gamepad
    
    @property
    def uptime(self) -> Optional[float]:
        """Get connection uptime in seconds (None if disconnected)."""
        with self._lock:
            if self._connection_time and self.is_connected:
                return (datetime.now() - self._connection_time).total_seconds()
            return None
    
    def add_status_callback(self, callback: Callable[[GamepadEvent], None]) -> None:
        """Register a callback for status change events."""
        with self._lock:
            self._status_callbacks.append(callback)
    
    def remove_status_callback(self, callback: Callable[[GamepadEvent], None]) -> None:
        """Unregister a status change callback."""
        with self._lock:
            if callback in self._status_callbacks:
                self._status_callbacks.remove(callback)
    
    def _notify_status(self, status: GamepadStatus, message: str, error: Optional[Exception] = None) -> None:
        """Notify all callbacks of a status change."""
        with self._lock:
            self._status = status
            event = GamepadEvent(
                status=status,
                timestamp=datetime.now(),
                message=message,
                error=error
            )
            callbacks = self._status_callbacks.copy()
        
        for callback in callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Callback error: {e}")
    
    def _create_gamepad(self) -> bool:
        """Create the virtual gamepad instance."""
        try:
            self._notify_status(GamepadStatus.CONNECTING, "Creating virtual gamepad...")
            self._gamepad = vg.VX360Gamepad()
            self._connection_time = datetime.now()
            self._notify_status(GamepadStatus.CONNECTED, "Virtual gamepad connected successfully!")
            logger.info("Virtual gamepad created successfully")
            return True
        except Exception as e:
            self._gamepad = None
            self._connection_time = None
            self._notify_status(GamepadStatus.ERROR, f"Failed to create gamepad: {e}", error=e)
            logger.error(f"Failed to create gamepad: {e}")
            return False
    
    def _destroy_gamepad(self) -> None:
        """Destroy the virtual gamepad instance."""
        with self._lock:
            if self._gamepad:
                try:
                    # Reset all inputs before destroying
                    self._gamepad.reset()
                    self._gamepad.update()
                except:
                    pass
                self._gamepad = None
            self._connection_time = None
    
    def _health_check_loop(self) -> None:
        """Health check thread loop."""
        logger.info("Health check thread started")
        while self._running:
            try:
                with self._lock:
                    if self._gamepad and self.is_connected:
                        # Try to send a minimal update as health check
                        try:
                            self._gamepad.update()
                        except Exception as e:
                            logger.warning(f"Health check failed: {e}")
                            self._handle_disconnect(e)
            except Exception as e:
                logger.error(f"Health check error: {e}")
            
            time.sleep(self.health_check_interval)
        logger.info("Health check thread stopped")
    
    def _anti_disconnect_loop(self) -> None:
        """Anti-disconnect thread loop - sends minimal input to keep connection alive."""
        logger.info("Anti-disconnect thread started")
        import random
        
        while self._running:
            try:
                with self._lock:
                    if self._gamepad and self.is_connected and self.anti_disconnect_enabled:
                        # Send tiny random values within deadzone
                        x = random.randint(-100, 100)
                        y = random.randint(-100, 100)
                        self._gamepad.left_joystick(x_value=x, y_value=y)
                        self._gamepad.update()
            except Exception as e:
                logger.debug(f"Anti-disconnect pulse error: {e}")
            
            time.sleep(self.anti_disconnect_interval)
        logger.info("Anti-disconnect thread stopped")
    
    def _wmi_monitor_loop(self) -> None:
        """WMI-based device change monitoring thread."""
        try:
            import wmi
            import pythoncom
            
            logger.info("WMI device monitor thread started")
            pythoncom.CoInitialize()
            
            c = wmi.WMI()
            watcher = c.Win32_DeviceChangeEvent.watch_for(
                notification_type="Creation,Deletion"
            )
            
            while self._running:
                try:
                    event = watcher(timeout_ms=1000)
                    if event:
                        event_type = event.EventType
                        if event_type == 2:  # Device arrival
                            logger.info("WMI: Device connected")
                        elif event_type == 3:  # Device removal
                            logger.warning("WMI: Device disconnected")
                            if self.is_connected:
                                self._handle_disconnect(Exception("Device removed"))
                except wmi.x_wmi_timed_out:
                    pass
                except Exception as e:
                    logger.debug(f"WMI event error: {e}")
            
            pythoncom.CoUninitialize()
            logger.info("WMI device monitor thread stopped")
            
        except ImportError:
            logger.warning("WMI module not available - device change monitoring disabled")
            logger.info("Install with: pip install WMI")
        except Exception as e:
            logger.error(f"WMI monitor error: {e}")
    
    def _handle_disconnect(self, error: Optional[Exception] = None) -> None:
        """Handle gamepad disconnection."""
        with self._lock:
            if self._status == GamepadStatus.DISCONNECTED:
                return
            
            self._destroy_gamepad()
            self._notify_status(
                GamepadStatus.DISCONNECTED,
                f"Gamepad disconnected: {error}" if error else "Gamepad disconnected",
                error=error
            )
            
            if self.auto_reconnect:
                self._start_reconnect()
    
    def _start_reconnect(self) -> None:
        """Start the reconnection process."""
        def reconnect_task():
            attempt = 0
            while self._running and self.status != GamepadStatus.CONNECTED:
                attempt += 1
                if self.max_reconnect_attempts > 0 and attempt > self.max_reconnect_attempts:
                    self._notify_status(
                        GamepadStatus.ERROR,
                        f"Max reconnection attempts ({self.max_reconnect_attempts}) exceeded"
                    )
                    break
                
                self._notify_status(
                    GamepadStatus.RECONNECTING,
                    f"Reconnection attempt {attempt}..."
                )
                self._reconnect_count += 1
                
                time.sleep(self.reconnect_delay)
                
                if self._running and self._create_gamepad():
                    logger.info(f"Reconnected after {attempt} attempt(s)")
                    break
        
        thread = threading.Thread(target=reconnect_task, daemon=True)
        thread.start()
    
    def start(self) -> bool:
        """
        Start the gamepad monitor.
        
        Returns:
            True if gamepad was successfully created, False otherwise.
        """
        if self._running:
            logger.warning("Monitor already running")
            return self.is_connected
        
        self._running = True
        self._reconnect_count = 0
        
        # Create gamepad
        success = self._create_gamepad()
        
        # Start health check thread
        self._health_thread = threading.Thread(target=self._health_check_loop, daemon=True)
        self._health_thread.start()
        
        # Start anti-disconnect thread
        if self.anti_disconnect_enabled:
            self._anti_disconnect_thread = threading.Thread(target=self._anti_disconnect_loop, daemon=True)
            self._anti_disconnect_thread.start()
        
        # Start WMI monitor thread
        self._wmi_thread = threading.Thread(target=self._wmi_monitor_loop, daemon=True)
        self._wmi_thread.start()
        
        return success
    
    def stop(self) -> None:
        """Stop the gamepad monitor and release resources."""
        logger.info("Stopping gamepad monitor...")
        self._running = False
        
        # Wait for threads to finish
        for thread in [self._health_thread, self._anti_disconnect_thread, self._wmi_thread]:
            if thread and thread.is_alive():
                thread.join(timeout=2.0)
        
        self._destroy_gamepad()
        self._notify_status(GamepadStatus.DISCONNECTED, "Monitor stopped")
        logger.info("Gamepad monitor stopped")
    
    def get_stats(self) -> dict:
        """Get current monitor statistics."""
        with self._lock:
            return {
                "status": self._status.value,
                "connected": self.is_connected,
                "uptime_seconds": self.uptime,
                "connection_time": self._connection_time.isoformat() if self._connection_time else None,
                "reconnect_count": self._reconnect_count,
                "auto_reconnect": self.auto_reconnect,
                "anti_disconnect_enabled": self.anti_disconnect_enabled
            }
    
    # Gamepad control methods (pass-through when connected)
    
    def left_joystick(self, x: int, y: int) -> bool:
        """Set left joystick position. Returns True if successful."""
        with self._lock:
            if self._gamepad and self.is_connected:
                try:
                    self._gamepad.left_joystick(x_value=x, y_value=y)
                    return True
                except:
                    pass
            return False
    
    def right_joystick(self, x: int, y: int) -> bool:
        """Set right joystick position. Returns True if successful."""
        with self._lock:
            if self._gamepad and self.is_connected:
                try:
                    self._gamepad.right_joystick(x_value=x, y_value=y)
                    return True
                except:
                    pass
            return False
    
    def press_button(self, button: int) -> bool:
        """Press a button. Returns True if successful."""
        with self._lock:
            if self._gamepad and self.is_connected:
                try:
                    self._gamepad.press_button(button=button)
                    return True
                except:
                    pass
            return False
    
    def release_button(self, button: int) -> bool:
        """Release a button. Returns True if successful."""
        with self._lock:
            if self._gamepad and self.is_connected:
                try:
                    self._gamepad.release_button(button=button)
                    return True
                except:
                    pass
            return False
    
    def update(self) -> bool:
        """Update the gamepad state. Returns True if successful."""
        with self._lock:
            if self._gamepad and self.is_connected:
                try:
                    self._gamepad.update()
                    return True
                except:
                    pass
            return False


def main():
    """Demo main function."""
    print("=" * 60)
    print("  Advanced Virtual Gamepad Connection Monitor")
    print("=" * 60)
    print()
    
    # Status change callback
    def on_status_change(event: GamepadEvent):
        status_icons = {
            GamepadStatus.DISCONNECTED: "❌",
            GamepadStatus.CONNECTING: "🔄",
            GamepadStatus.CONNECTED: "✅",
            GamepadStatus.RECONNECTING: "🔃",
            GamepadStatus.ERROR: "⚠️"
        }
        icon = status_icons.get(event.status, "❓")
        print(f"{icon} [{event.timestamp.strftime('%H:%M:%S')}] {event.status.value.upper()}: {event.message}")
    
    # Create monitor
    monitor = VirtualGamepadMonitor(
        auto_reconnect=True,
        reconnect_delay=2.0,
        max_reconnect_attempts=0,  # Infinite retries
        health_check_interval=1.0,
        anti_disconnect_enabled=True,
        anti_disconnect_interval=0.5
    )
    
    # Register callback
    monitor.add_status_callback(on_status_change)
    
    # Start monitoring
    print("Starting monitor...")
    print()
    
    if not monitor.start():
        print("\n⚠️ Failed to create initial gamepad connection!")
        print("Will attempt to reconnect automatically...")
    
    print("\nPress Ctrl+C to stop monitoring.\n")
    print("-" * 60)
    
    try:
        # Main loop - show stats periodically
        while True:
            time.sleep(5)
            stats = monitor.get_stats()
            uptime = stats.get('uptime_seconds')
            uptime_str = f"{uptime:.1f}s" if uptime else "N/A"
            print(f"📊 Stats: Status={stats['status']}, Uptime={uptime_str}, Reconnects={stats['reconnect_count']}")
            
    except KeyboardInterrupt:
        print("\n" + "-" * 60)
        print("\n🛑 Stopping monitor...")
    finally:
        monitor.stop()
        print("\n✅ Monitor stopped. Goodbye!")


if __name__ == "__main__":
    main()

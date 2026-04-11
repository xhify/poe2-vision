"""
Kalman Filter tracker for P1/P2 position prediction.
Used between YOLO detection frames to maintain smooth position estimates.
"""
import cv2
import numpy as np


class KalmanTracker:
    """
    Tracks a single point (P1 or P2) using a Kalman Filter.
    State: [x, y, vx, vy]  (position + velocity)
    Measurement: [x, y]
    """

    def __init__(self, process_noise=5e-3, measurement_noise=5e-2):
        """
        Args:
            process_noise: Lower = smoother predictions, trusts the motion model more.
                Tuned down from 1e-2 for PoE2's relatively predictable player movement.
            measurement_noise: Lower = trusts detection results more.
                Tuned down from 1e-1 since YOLO detections are fairly accurate.
        """
        self.kf = cv2.KalmanFilter(4, 2)  # 4 state dims, 2 measurement dims

        # Transition matrix (constant velocity model)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)

        # Measurement matrix: we observe [x, y]
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

        self._initialized = False
        self._frames_without_measurement = 0
        self.max_coast_frames = 10  # Reduced from 15: ~330ms @ 30FPS before losing target

    def update(self, measurement):
        """
        Update tracker with a new measurement (detection result).

        Args:
            measurement: (x, y) tuple or None if not detected

        Returns:
            (x, y) estimated position, or None if tracker has lost the target
        """
        if measurement is not None:
            mx, my = measurement
            meas = np.array([[np.float32(mx)], [np.float32(my)]])

            if not self._initialized:
                # Initialize state with first measurement (zero velocity)
                self.kf.statePost = np.array(
                    [[np.float32(mx)], [np.float32(my)], [0.0], [0.0]],
                    dtype=np.float32,
                )
                self._initialized = True
                self._frames_without_measurement = 0
                return (int(mx), int(my))

            # Predict then correct
            self.kf.predict()
            corrected = self.kf.correct(meas)
            self._frames_without_measurement = 0
            return (int(corrected[0, 0]), int(corrected[1, 0]))

        else:
            # No measurement — predict only (coast)
            if not self._initialized:
                return None

            self._frames_without_measurement += 1
            if self._frames_without_measurement > self.max_coast_frames:
                return None  # Lost target

            predicted = self.kf.predict()
            return (int(predicted[0, 0]), int(predicted[1, 0]))

    def reset(self):
        """Reset tracker state."""
        self._initialized = False
        self._frames_without_measurement = 0
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

    @property
    def is_tracking(self):
        return self._initialized and self._frames_without_measurement <= self.max_coast_frames

    @property
    def velocity(self):
        """Return current estimated velocity (vx, vy) or (0, 0)."""
        if not self._initialized:
            return (0.0, 0.0)
        state = self.kf.statePost
        return (float(state[2, 0]), float(state[3, 0]))

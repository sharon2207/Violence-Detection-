"""
Low-Light Enhancement Module
==============================
Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) per-frame
to improve visibility in poorly-lit elevator/CCTV footage before running
motion detection, YOLO, and the ML violence classifier.

Usage:
    from low_light_enhancer import LowLightEnhancer
    enhancer = LowLightEnhancer()
    enhanced_frame = enhancer.enhance(frame)
"""

import cv2
import numpy as np


class LowLightEnhancer:
    """
    Real-time low-light enhancer using CLAHE on the L-channel of LAB colour space.

    Strategy:
    - Convert BGR -> LAB
    - Apply CLAHE only to the L (luminance) channel  -- preserves colour
    - Convert back to BGR
    - Only run enhancement when the frame is detected as dark (adaptive skip)

    This avoids over-brightening normal frames and keeps CPU usage low.
    """

    def __init__(self,
                 clip_limit: float = 3.0,
                 tile_grid_size: tuple = (8, 8),
                 dark_threshold: float = 80.0,
                 always_enhance: bool = False):
        """
        Args:
            clip_limit:      CLAHE clipping limit — higher = more contrast boost.
                             3.0 is a good balance; go up to 5.0 for very dark footage.
            tile_grid_size:  Grid for CLAHE tiles. (8,8) works well for 480×360 frames.
            dark_threshold:  Average luminance (0-255) below which enhancement runs.
                             Frames brighter than this are returned unchanged.
            always_enhance:  If True, enhance every frame regardless of brightness.
        """
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                     tileGridSize=tile_grid_size)
        self.dark_threshold = dark_threshold
        self.always_enhance = always_enhance

        # Rolling brightness average for adaptive detection (last 30 frames)
        self._brightness_history = []
        self._history_maxlen = 30

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enhance(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Enhance a single BGR frame for low-light conditions.

        Returns the enhanced frame (or original if bright enough and
        always_enhance is False).
        """
        if frame_bgr is None:
            return frame_bgr

        # Track average brightness
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        avg_brightness = float(np.mean(gray))
        self._update_brightness(avg_brightness)

        # Decide whether to enhance
        if not self.always_enhance and avg_brightness >= self.dark_threshold:
            return frame_bgr

        # CLAHE on LAB L-channel
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enhanced = self.clahe.apply(l_ch)
        lab_enhanced = cv2.merge([l_enhanced, a_ch, b_ch])
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        return enhanced

    def is_low_light(self) -> bool:
        """Returns True if recent frames have been consistently dark."""
        if not self._brightness_history:
            return False
        return float(np.mean(self._brightness_history)) < self.dark_threshold

    def get_avg_brightness(self) -> float:
        """Returns rolling average brightness of recent frames (0-255)."""
        if not self._brightness_history:
            return 128.0
        return float(np.mean(self._brightness_history))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_brightness(self, value: float):
        self._brightness_history.append(value)
        if len(self._brightness_history) > self._history_maxlen:
            self._brightness_history.pop(0)

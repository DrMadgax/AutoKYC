import time
import numpy as np
from typing import Dict, Any, Optional, Tuple

class ActiveChallengeDetector:
    """
    Active Liveness Challenge using 5-point facial landmarks or head turn geometry.
    Prevents pre-recorded video or static photo spoof attacks by requiring a real-time action.
    """
    def __init__(self, challenge_type: str = "turn", timeout_sec: float = 6.0):
        self.challenge_type = challenge_type  # "turn_left", "turn_right", or "center"
        self.timeout_sec = timeout_sec
        self.start_time: Optional[float] = None
        self.passed: bool = False
        self.active_prompt: str = ""
        self._current_target: str = "turn_right"

    def start_challenge(self, target: Optional[str] = None):
        """Starts a new active challenge."""
        if target is None:
            # Pick a target direction
            target = np.random.choice(["turn_right", "turn_left"])
        self._current_target = target
        self.start_time = time.time()
        self.passed = False
        
        if self._current_target == "turn_right":
            self.active_prompt = "ACTION REQUIRED: Turn head slightly RIGHT"
        elif self._current_target == "turn_left":
            self.active_prompt = "ACTION REQUIRED: Turn head slightly LEFT"
        else:
            self.active_prompt = "ACTION REQUIRED: Look directly at CAMERA"

    def update(self, face_landmarks: np.ndarray) -> Tuple[bool, str, float]:
        """
        Updates challenge status from 5 YuNet facial landmarks:
        [r_eye_x, r_eye_y, l_eye_x, l_eye_y, nose_x, nose_y, r_mouth_x, r_mouth_y, l_mouth_x, l_mouth_y]
        
        Returns:
            (passed, prompt, progress_ratio)
        """
        if self.passed:
            return True, "Active Challenge Passed!", 1.0

        if self.start_time is None:
            self.start_challenge()

        elapsed = time.time() - self.start_time
        if elapsed > self.timeout_sec:
            return False, "Challenge Timed Out. Please retry.", 0.0

        # Compute horizontal ratio of nose between left and right eyes
        # Note: In image coordinates, 'right eye' from viewer's perspective vs user
        r_eye_x = face_landmarks[0]
        l_eye_x = face_landmarks[2]
        nose_x = face_landmarks[4]

        d_right = abs(nose_x - r_eye_x)
        d_left = abs(l_eye_x - nose_x)

        if d_left + d_right < 1e-4:
            ratio = 1.0
        else:
            ratio = d_right / max(1e-4, d_left)

        # Yaw detection logic:
        # Looking straight: ratio ~ 0.8 - 1.2
        # Head turned right (subject's right / viewer's left): ratio < 0.6
        # Head turned left (subject's left / viewer's right): ratio > 1.6
        if self._current_target == "turn_right" and ratio < 0.65:
            self.passed = True
            return True, "Great! Turn detected.", 1.0
        elif self._current_target == "turn_left" and ratio > 1.55:
            self.passed = True
            return True, "Great! Turn detected.", 1.0

        time_left = max(0.0, self.timeout_sec - elapsed)
        prompt = f"{self.active_prompt} ({time_left:.1f}s)"
        return False, prompt, time_left / self.timeout_sec

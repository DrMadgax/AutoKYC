import os
import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any, List

class FaceDetector:
    """Pre-trained YuNet face detector with landmark extraction."""
    def __init__(
        self,
        model_path: str = "weights/face_detection_yunet_2023mar.onnx",
        conf_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        top_k: int = 5000
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YuNet model weights not found at: {model_path}")
            
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._current_size = (320, 320)
        
        self.detector = cv2.FaceDetectorYN.create(
            self.model_path,
            "",
            self._current_size,
            self.conf_threshold,
            self.nms_threshold,
            self.top_k
        )

    def detect(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Detects faces in an image.
        Returns faces array of shape (N, 15) or None.
        Each row: [x, y, w, h, r_eye_x, r_eye_y, l_eye_x, l_eye_y, nose_x, nose_y,
                   r_mouth_x, r_mouth_y, l_mouth_x, l_mouth_y, score]
        """
        h, w = img_bgr.shape[:2]
        if self._current_size != (w, h):
            self.detector.setInputSize((w, h))
            self._current_size = (w, h)
            
        _, faces = self.detector.detect(img_bgr)
        return faces

    def get_primary_face(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Returns the most prominent (largest area * confidence) face."""
        faces = self.detect(img_bgr)
        if faces is None or len(faces) == 0:
            return None
            
        # Select face with maximum area * score
        def face_score(f):
            w = f[2]
            h = f[3]
            score = f[14]
            return (w * h) * score
            
        best_face = max(faces, key=face_score)
        return best_face

    def crop_face(
        self,
        img_bgr: np.ndarray,
        face: np.ndarray,
        target_size: Tuple[int, int] = (224, 224),
        margin: float = 0.20
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Crops face with optional margin, returning (cropped_bgr, (x1, y1, x2, y2)).
        """
        ih, iw = img_bgr.shape[:2]
        x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
        
        mx = int(w * margin)
        my = int(h * margin)
        
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(iw, x + w + mx)
        y2 = min(ih, y + h + my)
        
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            crop = cv2.resize(img_bgr, target_size)
        else:
            crop = cv2.resize(crop, target_size, interpolation=cv2.INTER_LINEAR)
            
        return crop, (x1, y1, x2, y2)

import os
import cv2
import numpy as np
from typing import Dict, Any, Optional, Union
from kyc_core.detector import FaceDetector
from kyc_core.face_matcher import FaceRecognizer, enhance_id_photo

class IDCardChecker:
    """Processes ID card image, extracts portrait photo, validates quality, and computes embedding."""
    def __init__(
        self,
        detector: FaceDetector,
        recognizer: FaceRecognizer,
        min_face_size_px: int = 40,
        min_blur_score: float = 20.0
    ):
        self.detector = detector
        self.recognizer = recognizer
        self.min_face_size_px = min_face_size_px
        self.min_blur_score = min_blur_score

    def check_blur(self, img_bgr: np.ndarray) -> float:
        """Computes variance of Laplacian as a blur/sharpness metric."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def process_id_card(self, id_input: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        Processes an ID card from file path or image array.
        Includes enhancement for older or low-contrast card photos.
        """
        if isinstance(id_input, str):
            if not os.path.exists(id_input):
                return {"success": False, "error": f"ID card file not found: {id_input}"}
            img_bgr = cv2.imread(id_input)
            if img_bgr is None:
                return {"success": False, "error": f"Could not decode image at {id_input}"}
        elif isinstance(id_input, np.ndarray):
            img_bgr = id_input
        else:
            return {"success": False, "error": "Invalid input type for ID card"}

        # 1. Attempt detection on original image
        primary_face = self.detector.get_primary_face(img_bgr)
        
        # 1b. If not detected (e.g. low-contrast/faded older ID), attempt detection on enhanced image
        enhanced_bgr = None
        if primary_face is None:
            enhanced_bgr = enhance_id_photo(img_bgr)
            primary_face = self.detector.get_primary_face(enhanced_bgr)

        if primary_face is None:
            return {
                "success": False,
                "error": "No face/portrait detected on ID card. Ensure ID is clearly visible and well-lit."
            }

        x, y, w, h = int(primary_face[0]), int(primary_face[1]), int(primary_face[2]), int(primary_face[3])
        if w < self.min_face_size_px or h < self.min_face_size_px:
            return {
                "success": False,
                "error": f"Portrait on ID is too small ({w}x{h} px). Minimum required: {self.min_face_size_px} px."
            }

        source_img = enhanced_bgr if enhanced_bgr is not None else img_bgr

        # 2. Extract portrait crop and check sharpness
        crop, _ = self.detector.crop_face(source_img, primary_face, target_size=(160, 160), margin=0.15)
        sharpness = self.check_blur(crop)

        # 3. Canonical alignment and feature extraction with ID enhancement enabled
        aligned = self.recognizer.align_face(source_img, primary_face)
        embedding = self.recognizer.extract_features(source_img, primary_face, is_id_card=True)

        return {
            "success": True,
            "error": None,
            "portrait_bgr": crop,
            "aligned_face": aligned,
            "embedding": embedding,
            "sharpness": sharpness,
            "face_box": (x, y, w, h)
        }

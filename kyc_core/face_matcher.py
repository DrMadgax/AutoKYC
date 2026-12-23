import os
import cv2
import numpy as np
from typing import Optional, Tuple, Union

# Canonical ArcFace 112x112 5-point reference landmarks
ARCFACE_REF_5PTS = np.array([
    [38.2946, 51.6963],  # right eye
    [73.5318, 51.5014],  # left eye
    [56.0252, 71.7366],  # nose tip
    [41.5493, 92.3655],  # right mouth corner
    [70.7299, 92.2041]   # left mouth corner
], dtype=np.float32)

def enhance_id_photo(img_bgr: np.ndarray) -> np.ndarray:
    """
    Enhances older, faded, or scanned ID card photos:
    1. Color-cast correction (Gray World assumption) to fix paper yellowing/aging.
    2. CLAHE (Contrast-Limited Adaptive Histogram Equalization) on luminance.
    3. Mild unsharp masking to restore blurred facial contours.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr

    # 1. Color cast correction (Gray World algorithm)
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    b_avg, g_avg, r_avg = np.mean(b), np.mean(g), np.mean(r)
    gray_avg = (b_avg + g_avg + r_avg) / 3.0
    
    if b_avg > 0 and g_avg > 0 and r_avg > 0:
        b = np.clip(b * (gray_avg / b_avg), 0, 255)
        g = np.clip(g * (gray_avg / g_avg), 0, 255)
        r = np.clip(r * (gray_avg / r_avg), 0, 255)
        balanced = cv2.merge([b, g, r]).astype(np.uint8)
    else:
        balanced = img_bgr.copy()

    # 2. CLAHE on L channel of LAB color space
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l, a, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l_clahe, a, b_ch]), cv2.COLOR_LAB2BGR)

    # 3. Mild unsharp masking to sharpen facial features
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.25, gaussian, -0.25, 0)

    return sharpened

class FaceRecognizer:
    """
    State-of-the-art Biometric Matcher supporting:
    - 'arcface': ResNet-50 w600k (512-d embeddings), optimized for cross-age and ID photos.
    - 'sface': OpenCV SFace (128-d embeddings), lightweight baseline.
    """
    def __init__(
        self,
        model_type: str = "arcface",
        arcface_path: str = "weights/w600k_r50.onnx",
        sface_path: str = "weights/face_recognition_sface_2021dec.onnx",
        cosine_threshold: Optional[float] = None
    ):
        self.model_type = model_type.lower()
        
        if self.model_type == "arcface":
            if not os.path.exists(arcface_path):
                raise FileNotFoundError(f"ArcFace weights not found at: {arcface_path}")
            self.model_path = arcface_path
            self.net = cv2.dnn.readNetFromONNX(arcface_path)
            # Default cross-age cosine threshold for ArcFace w600k is 0.35
            self.cosine_threshold = cosine_threshold if cosine_threshold is not None else 0.35
            self.sface = None
        else:
            if not os.path.exists(sface_path):
                raise FileNotFoundError(f"SFace weights not found at: {sface_path}")
            self.model_path = sface_path
            self.sface = cv2.FaceRecognizerSF.create(sface_path, "")
            self.cosine_threshold = cosine_threshold if cosine_threshold is not None else 0.363
            self.net = None

    def align_face(self, img_bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
        """
        Aligns the detected face into canonical 112x112 portrait using 5 facial landmarks.
        """
        if self.model_type == "sface":
            return self.sface.alignCrop(img_bgr, face)

        # ArcFace 5-point similarity alignment
        pts = np.array([
            [face[4], face[5]],   # right eye
            [face[6], face[7]],   # left eye
            [face[8], face[9]],   # nose
            [face[10], face[11]], # right mouth
            [face[12], face[13]]  # left mouth
        ], dtype=np.float32)

        tform, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_REF_5PTS)
        if tform is None:
            # Fallback crop
            x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
            crop = img_bgr[max(0, y):y+h, max(0, x):x+w]
            return cv2.resize(crop, (112, 112))

        aligned = cv2.warpAffine(img_bgr, tform, (112, 112), borderValue=0.0)
        return aligned

    def extract_features(
        self,
        img_bgr: np.ndarray,
        face: np.ndarray,
        is_id_card: bool = False
    ) -> np.ndarray:
        """
        Extracts normalized biometric facial embedding vector (512-d for ArcFace, 128-d for SFace).
        Applies image restoration if `is_id_card=True`.
        """
        input_img = enhance_id_photo(img_bgr) if is_id_card else img_bgr
        aligned = self.align_face(input_img, face)

        if self.model_type == "sface":
            feat = self.sface.feature(aligned)
            return feat

        # ArcFace forward pass
        blob = cv2.dnn.blobFromImage(
            aligned,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True
        )
        self.net.setInput(blob)
        feat = self.net.forward()
        feat = feat / np.linalg.norm(feat, axis=1, keepdims=True)
        return feat

    def match(self, feat1: np.ndarray, feat2: np.ndarray) -> Tuple[float, float, bool]:
        """
        Matches two feature embeddings via cosine similarity.
        Returns:
            cosine_similarity: raw cosine score [-1, 1]
            match_percentage: normalized confidence score [0, 100]%
            is_match: boolean decision based on cosine_threshold
        """
        if self.model_type == "sface":
            cosine_sim = float(self.sface.match(feat1, feat2, cv2.FaceRecognizerSF_FR_COSINE))
        else:
            cosine_sim = float(np.dot(feat1, feat2.T)[0, 0])

        # Convert to intuitive human-readable match percentage
        # Threshold maps to 65% baseline confidence
        if cosine_sim >= self.cosine_threshold:
            ratio = (cosine_sim - self.cosine_threshold) / max(1e-6, (1.0 - self.cosine_threshold))
            match_percentage = 65.0 + ratio * 34.9
        else:
            ratio = max(0.0, (cosine_sim + 0.1) / max(1e-6, (self.cosine_threshold + 0.1)))
            match_percentage = min(64.9, ratio * 64.9)

        match_percentage = float(np.clip(match_percentage, 0.0, 99.9))
        is_match = cosine_sim >= self.cosine_threshold

        return cosine_sim, match_percentage, is_match

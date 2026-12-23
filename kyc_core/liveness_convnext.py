import os
import sys
from collections import deque
from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np
import torch
from PIL import Image

CLASS_NAMES_5 = [
    "Live",
    "Print Attack",
    "Replay Attack",
    "Mask Attack",
    "Disguise/Partial Attack"
]

class ConvNeXtLivenessDetector:
    """
    Wrapper for the user's trained Dual-Stream ConvNeXt-Tiny + CBAM Liveness Model.
    Processes Spatial RGB crop + 2D FFT Magnitude Spectrum.
    """
    def __init__(
        self,
        checkpoint_path: str = "D:/NewLivenessDetection/checkpoints/backup/dual_stream_cbam/best_model.pth",
        project_root: str = "D:/NewLivenessDetection",
        device: str = "cuda",
        live_threshold: float = 0.70,
        history_len: int = 8
    ):
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.live_threshold = live_threshold
        self.history_len = history_len
        self.score_history = deque(maxlen=history_len)

        # Add project root to sys.path to load custom layers/models
        if os.path.exists(project_root) and project_root not in sys.path:
            sys.path.insert(0, project_root)

        from models.dual_convnext_liveness import DualConvNeXtLiveness
        from datasets.transforms.spatial_transforms import (
            get_spatial_val_transforms,
            get_frequency_normalization_transforms
        )
        from datasets.transforms.frequency_transforms import compute_fft_magnitude_spectrum

        self.compute_fft = compute_fft_magnitude_spectrum
        self.spatial_transform = get_spatial_val_transforms(224)
        self.freq_transform = get_frequency_normalization_transforms()

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Liveness checkpoint not found at: {checkpoint_path}")

        print(f"[ConvNeXtLiveness] Loading weights from {checkpoint_path}...")
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        cfg = ckpt.get("config", {})

        self.model = DualConvNeXtLiveness(
            mode=cfg.get("mode", "dual_stream"),
            backbone_name=cfg.get("backbone", "convnext_tiny"),
            pretrained=False,
            use_cbam=cfg.get("use_cbam", True),
            fusion_type=cfg.get("fusion_type", "concat"),
            num_classes=cfg.get("num_classes", 5)
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device)
        self.model.eval()
        print(f"[ConvNeXtLiveness] Successfully initialized on {self.device}.")

    def reset(self):
        """Resets temporal smoothing history."""
        self.score_history.clear()

    def predict_face(self, face_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Runs dual-stream inference on an aligned face BGR crop.
        Returns:
            {
                "live_score": float,            # Smoothed probability of Live
                "instant_live_score": float,    # Instant frame probability
                "predicted_class": str,         # Most probable category
                "is_live": bool,                # Whether smoothed score >= threshold
                "class_probabilities": dict     # Probabilities for all 5 classes
            }
        """
        # Convert BGR to RGB PIL image for transforms
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(face_rgb).resize((224, 224), Image.BILINEAR)

        # 1. Spatial stream tensor
        spatial_tensor = self.spatial_transform(pil_img).unsqueeze(0).to(self.device)

        # 2. Frequency stream tensor (2D-FFT log-magnitude)
        face_np = np.array(pil_img)
        fft_np = self.compute_fft(face_np, shift=True, log_scale=True)
        fft_tensor = torch.from_numpy(fft_np).permute(2, 0, 1).float()
        freq_tensor = self.freq_transform(fft_tensor).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(spatial_tensor, freq_tensor)
            probs = outputs["probs"].cpu().numpy()[0]

        instant_live_score = float(probs[0])
        self.score_history.append(instant_live_score)
        smoothed_live_score = float(np.mean(self.score_history))

        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES_5[pred_idx] if pred_idx < len(CLASS_NAMES_5) else f"Class_{pred_idx}"

        class_probs = {
            CLASS_NAMES_5[i]: float(probs[i])
            for i in range(min(len(probs), len(CLASS_NAMES_5)))
        }

        is_live = smoothed_live_score >= self.live_threshold

        return {
            "live_score": smoothed_live_score,
            "instant_live_score": instant_live_score,
            "predicted_class": pred_label,
            "is_live": is_live,
            "class_probabilities": class_probs
        }

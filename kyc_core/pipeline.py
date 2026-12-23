import time
from enum import Enum
from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np

from kyc_core.detector import FaceDetector
from kyc_core.face_matcher import FaceRecognizer
from kyc_core.liveness_convnext import ConvNeXtLivenessDetector
from kyc_core.active_liveness import ActiveChallengeDetector
from kyc_core.id_checker import IDCardChecker

class KYCState(Enum):
    AWAITING_ID = "AWAITING_ID"
    LIVENESS_CHECK = "LIVENESS_CHECK"
    ACTIVE_CHALLENGE = "ACTIVE_CHALLENGE"
    MATCHING = "MATCHING"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"

class KYCPipeline:
    """
    End-to-end KYC Verification Pipeline combining:
    1. Pre-trained YuNet Face Detection
    2. ConvNeXt Dual-Stream Passive Liveness Anti-Spoofing
    3. Landmark-based Active Liveness
    4. ID Card Portrait Extraction (Manual upload or snapshot)
    5. SFace 128-d Biometric Verification
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize modules
        print("[KYCPipeline] Initializing Face Detector...")
        rec_cfg = config.get("recognition", {})
        self.detector = FaceDetector(
            model_path=rec_cfg.get("detector_onnx", "weights/face_detection_yunet_2023mar.onnx"),
            conf_threshold=rec_cfg.get("det_confidence_thresh", 0.60),
            nms_threshold=rec_cfg.get("det_nms_thresh", 0.30)
        )
        
        print("[KYCPipeline] Initializing Biometric Face Recognizer...")
        model_type = rec_cfg.get("model_type", "arcface")
        self.recognizer = FaceRecognizer(
            model_type=model_type,
            arcface_path=rec_cfg.get("arcface_onnx", "weights/w600k_r50.onnx"),
            sface_path=rec_cfg.get("sface_onnx", "weights/face_recognition_sface_2021dec.onnx"),
            cosine_threshold=rec_cfg.get("cosine_threshold", 0.33)
        )
        print(f"[KYCPipeline] Initialized {model_type.upper()} Face Recognizer (Threshold: {self.recognizer.cosine_threshold})")
        
        print("[KYCPipeline] Initializing ConvNeXt Liveness Detector...")
        liv_cfg = config.get("liveness", {})
        self.liveness = ConvNeXtLivenessDetector(
            checkpoint_path=liv_cfg.get("checkpoint_path"),
            project_root=liv_cfg.get("project_root"),
            device=config.get("device", "cuda"),
            live_threshold=liv_cfg.get("live_threshold", 0.70),
            history_len=liv_cfg.get("history_len", 8)
        )
        
        self.id_checker = IDCardChecker(self.detector, self.recognizer)
        
        act_cfg = config.get("active_challenge", {})
        self.use_active = act_cfg.get("enabled", True)
        self.active_detector = (
            ActiveChallengeDetector(
                challenge_type=act_cfg.get("challenge_type", "turn"),
                timeout_sec=act_cfg.get("timeout_sec", 6.0),
            )
            if self.use_active
            else None
        )

        # State tracking
        self.state = KYCState.AWAITING_ID
        self.id_data: Optional[Dict[str, Any]] = None
        self.live_face_embeddings = []
        self.stable_live_frames = 0
        self.required_stable_frames = 5
        self.verification_result: Optional[Dict[str, Any]] = None

    def reset(self):
        """Resets the pipeline for a new verification session."""
        self.state = KYCState.AWAITING_ID if self.id_data is None else KYCState.LIVENESS_CHECK
        self.live_face_embeddings.clear()
        self.stable_live_frames = 0
        self.verification_result = None
        self.liveness.reset()
        if self.active_detector:
            self.active_detector.start_challenge()

    def set_id_card(self, id_input) -> Tuple[bool, str]:
        """Loads and processes the user's ID card."""
        res = self.id_checker.process_id_card(id_input)
        if not res["success"]:
            return False, res["error"]
        
        self.id_data = res
        self.state = KYCState.LIVENESS_CHECK
        self.reset()
        return True, "ID card portrait loaded successfully!"

    def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Processes one video frame from the webcam.
        Returns full diagnostics for visual display.
        """
        output = {
            "state": self.state,
            "face_detected": False,
            "face_box": None,
            "liveness_info": None,
            "active_prompt": "",
            "match_info": None,
            "status_message": "",
            "id_portrait": self.id_data["portrait_bgr"] if self.id_data else None,
            "decision": None
        }

        if self.state == KYCState.AWAITING_ID:
            output["status_message"] = "Upload ID Card (Press 'U' to browse file, or 'C' to capture ID)"
            return output

        if self.state in [KYCState.VERIFIED, KYCState.REJECTED]:
            output["decision"] = self.verification_result
            output["status_message"] = f"Result: {self.verification_result['verdict']} (Press 'R' to reset)"
            return output

        # Detect face in live frame
        face = self.detector.get_primary_face(frame_bgr)
        if face is None:
            output["status_message"] = "Please face the camera directly"
            self.stable_live_frames = max(0, self.stable_live_frames - 1)
            return output

        output["face_detected"] = True
        fx, fy, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
        output["face_box"] = (fx, fy, fw, fh)

        # Crop face for ConvNeXt liveness
        face_crop, _ = self.detector.crop_face(frame_bgr, face, target_size=(224, 224), margin=0.20)
        liv_res = self.liveness.predict_face(face_crop)
        output["liveness_info"] = liv_res

        # Phase 1: Passive Liveness check
        if self.state == KYCState.LIVENESS_CHECK:
            if liv_res["is_live"]:
                self.stable_live_frames += 1
                output["status_message"] = f"Verifying Liveness... ({self.stable_live_frames}/{self.required_stable_frames})"
                
                # Collect high-confidence live face embeddings
                live_emb = self.recognizer.extract_features(frame_bgr, face)
                self.live_face_embeddings.append(live_emb)

                if self.stable_live_frames >= self.required_stable_frames:
                    if self.use_active:
                        self.state = KYCState.ACTIVE_CHALLENGE
                        self.active_detector.start_challenge()
                    else:
                        self.state = KYCState.MATCHING
            else:
                self.stable_live_frames = 0
                output["status_message"] = f"Spoof Warning: {liv_res['predicted_class']} detected!"

        # Phase 2: Active Challenge
        elif self.state == KYCState.ACTIVE_CHALLENGE:
            landmarks = face[4:14]
            passed, prompt, _ = self.active_detector.update(landmarks)
            output["active_prompt"] = prompt
            output["status_message"] = prompt

            if passed:
                self.state = KYCState.MATCHING

        # Phase 3: Face Matching
        if self.state == KYCState.MATCHING:
            output["status_message"] = "Matching Live Face with ID Portrait..."
            
            # Average live embeddings for robustness
            if len(self.live_face_embeddings) > 0:
                stacked = np.concatenate(self.live_face_embeddings, axis=0)
                mean_live_emb = np.mean(stacked, axis=0, keepdims=True)
                mean_live_emb = mean_live_emb / np.linalg.norm(mean_live_emb, axis=1, keepdims=True)
            else:
                mean_live_emb = self.recognizer.extract_features(frame_bgr, face)

            id_emb = self.id_data["embedding"]
            cos_sim, match_pct, is_match = self.recognizer.match(mean_live_emb, id_emb)

            match_info = {
                "cosine_similarity": cos_sim,
                "match_percentage": match_pct,
                "is_match": is_match
            }
            output["match_info"] = match_info

            # Final decision
            verdict = "VERIFIED (MATCH)" if is_match else "REJECTED (MISMATCH)"
            self.verification_result = {
                "verdict": verdict,
                "match_percentage": match_pct,
                "cosine_similarity": cos_sim,
                "liveness_score": liv_res["live_score"],
                "liveness_class": liv_res["predicted_class"],
                "active_passed": True if not self.use_active else self.active_detector.passed,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }

            self.state = KYCState.VERIFIED if is_match else KYCState.REJECTED
            output["decision"] = self.verification_result

        return output

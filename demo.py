import os
import sys
import yaml
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog

from kyc_core.pipeline import KYCPipeline, KYCState

def select_file_dialog() -> str:
    """Opens a native Windows file selection dialog."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title="Select ID Card Image",
        filetypes=[
            ("Image files", "*.jpg;*.jpeg;*.png;*.webp;*.bmp"),
            ("All files", "*.*")
        ]
    )
    root.destroy()
    return file_path

def draw_header(frame: np.ndarray, title: str = "AutoKYC Biometric Verification"):
    """Draws a sleek header bar."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 44), (25, 25, 25), -1)
    cv2.putText(frame, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 215, 255), 2, cv2.LINE_AA)

def draw_footer_help(frame: np.ndarray):
    """Draws key shortcut hints."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 36), (w, h), (20, 20, 20), -1)
    hint = "[U] Upload ID Image   |   [C] Capture ID from Webcam   |   [R] Reset   |   [Q] Quit"
    cv2.putText(frame, hint, (16, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

def draw_liveness_bar(frame: np.ndarray, live_score: float, pred_class: str, is_live: bool):
    """Draws an anti-spoofing confidence gauge."""
    x, y, bw, bh = 20, 60, 240, 22
    cv2.rectangle(frame, (x - 2, y - 2), (x + bw + 2, y + bh + 2), (50, 50, 50), 1)
    
    fill_w = int(bw * np.clip(live_score, 0.0, 1.0))
    color = (0, 200, 0) if is_live else (0, 0, 220)
    cv2.rectangle(frame, (x, y), (x + fill_w, y + bh), color, -1)
    
    pct_text = f"Liveness: {live_score * 100:.1f}% ({pred_class})"
    cv2.putText(frame, pct_text, (x + 5, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

def draw_pip_portrait(frame: np.ndarray, portrait: np.ndarray, label: str = "ID Portrait"):
    """Draws small picture-in-picture box for the ID portrait."""
    h, w = frame.shape[:2]
    pw, ph = 100, 100
    px, py = w - pw - 16, 60
    
    # Border
    cv2.rectangle(frame, (px - 2, py - 20), (px + pw + 2, py + ph + 2), (40, 40, 40), -1)
    cv2.putText(frame, label, (px, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 215, 255), 1, cv2.LINE_AA)
    
    resized = cv2.resize(portrait, (pw, ph))
    frame[py:py+ph, px:px+pw] = resized

def draw_result_card(frame: np.ndarray, decision: dict, id_portrait: np.ndarray):
    """Draws final verification result overlay."""
    h, w = frame.shape[:2]
    cw, ch = 480, 220
    cx, cy = (w - cw) // 2, (h - ch) // 2
    
    # Dark semi-transparent card background
    overlay = frame.copy()
    cv2.rectangle(overlay, (cx, cy), (cx + cw, cy + ch), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    
    is_match = "VERIFIED" in decision["verdict"]
    border_color = (0, 220, 0) if is_match else (0, 0, 240)
    cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), border_color, 2)
    
    # Verdict Title
    title = "KYC VERIFICATION: PASSED" if is_match else "KYC VERIFICATION: FAILED"
    cv2.putText(frame, title, (cx + 20, cy + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, border_color, 2, cv2.LINE_AA)
    
    # Metrics
    m1 = f"Face Match Similarity: {decision['match_percentage']:.1f}% (Cosine: {decision['cosine_similarity']:.3f})"
    m2 = f"Passive Liveness Score: {decision['liveness_score']*100:.1f}% ({decision['liveness_class']})"
    m3 = f"Active Challenge: {'PASSED' if decision['active_passed'] else 'SKIPPED'}"
    
    cv2.putText(frame, m1, (cx + 20, cy + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, m2, (cx + 20, cy + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, m3, (cx + 20, cy + 144), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    
    hint = "Press [R] to start a new verification session"
    cv2.putText(frame, hint, (cx + 20, cy + 190), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 215, 255), 1, cv2.LINE_AA)

def main():
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        return

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print(" AutoKYC: Real-time Liveness & ID Card Verification")
    print("=" * 60)
    
    pipeline = KYCPipeline(config)
    
    cam_cfg = config.get("camera", {})
    cap = cv2.VideoCapture(cam_cfg.get("device_id", 0))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("width", 640))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 480))
    
    if not cap.isOpened():
        print("[Error] Could not open camera device. Please check camera connection.")
        return

    window_name = "AutoKYC - Demonstration Window"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    print("\nSystem ready! Demonstration controls:")
    print("  [U] Upload ID Card (opens file browser)")
    print("  [C] Capture ID Card from webcam frame")
    print("  [R] Reset session")
    print("  [Q] Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Warning] Failed to grab frame from camera.")
            break

        # Process frame through KYC Pipeline
        diag = pipeline.process_frame(frame)
        
        display_frame = frame.copy()
        draw_header(display_frame)
        draw_footer_help(display_frame)

        # Draw ID portrait thumbnail if loaded
        if diag["id_portrait"] is not None:
            draw_pip_portrait(display_frame, diag["id_portrait"])

        # Draw Face Bounding Box
        if diag["face_detected"] and diag["face_box"] is not None:
            fx, fy, fw, fh = diag["face_box"]
            box_color = (0, 220, 0) if (diag["liveness_info"] and diag["liveness_info"]["is_live"]) else (0, 0, 240)
            cv2.rectangle(display_frame, (fx, fy), (fx + fw, fy + fh), box_color, 2)

        # Draw Liveness Bar
        if diag["liveness_info"] is not None:
            liv = diag["liveness_info"]
            draw_liveness_bar(display_frame, liv["live_score"], liv["predicted_class"], liv["is_live"])

        # Draw Status Bar Prompt
        status_msg = diag["status_message"]
        if status_msg:
            cv2.rectangle(display_frame, (0, 44), (display_frame.shape[1], 75), (0, 0, 0), -1)
            cv2.putText(display_frame, status_msg, (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 2, cv2.LINE_AA)

        # Draw Final Result Modal Card
        if diag["decision"] is not None and diag["id_portrait"] is not None:
            draw_result_card(display_frame, diag["decision"], diag["id_portrait"])

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key in [ord('q'), ord('Q'), 27]:  # Esc or Q
            break
        elif key in [ord('u'), ord('U')]:    # Upload ID Image
            print("[AutoKYC] Opening file browser to upload ID card...")
            selected_path = select_file_dialog()
            if selected_path:
                print(f"[AutoKYC] Loading ID card: {selected_path}")
                ok, msg = pipeline.set_id_card(selected_path)
                print(f"[AutoKYC] {msg}")
        elif key in [ord('c'), ord('C')]:    # Capture ID from camera
            print("[AutoKYC] Capturing current frame as ID card...")
            ok, msg = pipeline.set_id_card(frame.copy())
            print(f"[AutoKYC] {msg}")
        elif key in [ord('r'), ord('R')]:    # Reset
            print("[AutoKYC] Resetting session...")
            pipeline.reset()

    cap.release()
    cv2.destroyAllWindows()
    print("[AutoKYC] Demonstration stopped.")

if __name__ == "__main__":
    main()

# AutoKYC: Real-Time Liveness & ID Card Verification

A streamlined, high-accuracy Video KYC verification pipeline running locally on RTX 4050 GPU.

## Key Features
- **Passive Anti-Spoofing**: Powered by your pre-trained Dual-Stream ConvNeXt-Tiny + CBAM model from `D:\NewLivenessDetection` (98.87% validation accuracy, 0.42% ACER). Detects print attacks, screen replays, and 3D masks.
- **Active Liveness Challenge**: Head pose / yaw response to verify user presence and defeat recorded video playback.
- **Pre-trained Facial Biometrics**: Deep 128-dimensional face embedding extraction via pre-trained SFace and YuNet (no training required).
- **ID Card Processing**: Supports manual upload of an ID card image (JPEG, PNG) via a file browser or direct webcam snapshot.
- **Real-Time Accuracy HUD**: Live liveness gauge, face bounding boxes, side-by-side ID card thumbnail, similarity %, and final verdict card.

## How to Run

### 1. Interactive Webcam Demo
Run the demo with your existing Python environment:
```powershell
& "D:\NewLivenessDetection\.venv\Scripts\python.exe" demo.py
```
- Press **`U`** to select an ID card image from your computer.
- Press **`C`** to capture an ID card held in front of the camera.
- Follow the on-screen instructions to verify your live face.
- Press **`R`** to reset for another test.

### 2. Command-Line Verification Tool
To test and demonstrate accuracy on image pairs directly:
```powershell
& "D:\NewLivenessDetection\.venv\Scripts\python.exe" verify_cli.py --live path/to/live_selfie.jpg --id path/to/id_card.jpg
```

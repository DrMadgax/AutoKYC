# AutoKYC: Real-Time Liveness & Cross-Age ID Verification

A real-time, edge-deployable Video KYC verification pipeline combining passive spatial-frequency anti-spoofing, active head-turn liveness, and cross-age ID portrait matching.

## Key Features
- **Passive Anti-Spoofing**: Powered by a Dual-Stream ConvNeXt-Tiny + CBAM model (spatial RGB + 2D-FFT frequency spectrum) from [Multiclass-Face-Anti-Spoofing](https://github.com/DrMadgax/Multiclass-Face-Anti-Spoofing). Detects print attacks, screen replays, and 3D masks.
- **Active Liveness Challenge**: Real-time left/right head yaw verification using 5-point YuNet facial landmarks to defeat static photos and pre-recorded video loops.
- **Cross-Age Facial Biometrics**: 512-d ArcFace ResNet-50 (`w600k_r50.onnx`) paired with Gray-World color constancy, CLAHE contrast restoration, and Umeyama 5-point affine alignment for older/degraded ID photos.
- **ID Card Processing**: Supports manual upload of an ID card image (`JPEG`, `PNG`, etc.) via file dialog or direct webcam snapshot.
- **Real-Time HUD**: Live liveness confidence gauge, face bounding boxes, ID portrait thumbnail, active challenge prompt, and final verification verdict card.

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Pre-Trained ONNX Weights
Run the helper script to download YuNet, SFace, and ArcFace (`w600k_r50.onnx`) into `weights/`:
```bash
python download_weights.py
```

### 3. Configure the Liveness Checkpoint
Clone [Multiclass-Face-Anti-Spoofing](https://github.com/DrMadgax/Multiclass-Face-Anti-Spoofing) and update `liveness.project_root` and `liveness.checkpoint_path` in `config.yaml` to point to your local repository and `best_model.pth` checkpoint.

## How to Run
```bash
python demo.py
```
- Press **`U`** to select an ID card image from your computer.
- Press **`C`** to capture an ID card held in front of the camera.
- Follow the on-screen instructions to complete passive + active liveness and matching.
- Press **`R`** to reset for another session, or **`Q`** / **`Esc`** to quit.

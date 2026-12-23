"""
Downloads the pre-trained ONNX weights required by AutoKYC into weights/.
- YuNet face detector (face_detection_yunet_2023mar.onnx)
- SFace face recognizer (face_recognition_sface_2021dec.onnx)
- ArcFace ResNet-50 w600k (w600k_r50.onnx) from InsightFace buffalo_l
"""

import os
import urllib.request
import zipfile

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")

DIRECT_URLS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}

BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)


def download_file(url: str, dest: str):
    print(f"[Download] Fetching {os.path.basename(dest)}...")
    urllib.request.urlretrieve(url, dest)
    print(f"[Download] Saved to {dest}")


def main():
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    for filename, url in DIRECT_URLS.items():
        dest = os.path.join(WEIGHTS_DIR, filename)
        if os.path.exists(dest):
            print(f"[Skip] {filename} already exists.")
        else:
            download_file(url, dest)

    arcface_dest = os.path.join(WEIGHTS_DIR, "w600k_r50.onnx")
    if os.path.exists(arcface_dest):
        print("[Skip] w600k_r50.onnx already exists.")
    else:
        zip_path = os.path.join(WEIGHTS_DIR, "buffalo_l.zip")
        download_file(BUFFALO_L_URL, zip_path)
        print("[Extract] Extracting w600k_r50.onnx from buffalo_l.zip...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open("w600k_r50.onnx") as src, open(arcface_dest, "wb") as dst:
                dst.write(src.read())
        os.remove(zip_path)
        print(f"[Extract] Saved to {arcface_dest}")

    print("\nAll ONNX weights are ready in weights/.")


if __name__ == "__main__":
    main()

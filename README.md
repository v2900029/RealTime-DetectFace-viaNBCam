# RealTime-DetectFace-viaNBCam

Real-time Face Detection using Laptop camera

## Requirements

* Python 3.13
* tensorflow == 2.22.1 (on macOS, Apple Silicon only)
* mtcnn == 1.0.0
* opencv-python == 4.14.0.94 (OpenCV 5 no longer ships `CascadeClassifier`)

Install:

    pip install -r requirements.txt

MTCNN runs on the first GPU that TensorFlow detects, otherwise on the CPU. To use an NVIDIA GPU on Linux or WSL2, also install the CUDA libraries (TensorFlow does not support GPUs on native Windows):

    pip install "tensorflow[and-cuda]==2.22.1"

When MTCNN starts, `ValueError: I/O operation on closed file` may be printed from `lz4/frame/__init__.py`. It is harmless: the weights are loaded correctly.

### YOLO (optional)

    pip install -r requirements-yolo.txt

You also need a YOLO model trained for **faces**, as an Ultralytics `.pt` file. Its class must be named `face`, `faces` or `human face`; other models, such as the standard COCO detection and pose models, are rejected. Only use model files from a source you trust; they are loaded in Ultralytics' restricted mode.

YOLO uses an NVIDIA GPU when the installed PyTorch supports it, otherwise the CPU. If you installed `tensorflow[and-cuda]`, use a separate virtual environment for YOLO: both install CUDA libraries, and they overwrite each other's files.

Ultralytics is licensed under AGPL-3.0 and sends anonymous usage statistics (no images) by default. Turn that off with `yolo settings sync=False`.

## USAGE

Using Notebook Camera (press `q` in the window to quit):

    python main.py --backend mtcnn     # MTCNN (default)
    python main.py --backend opencv    # OpenCV
    python main.py --backend yolo --model weights/yolo-face.pt    # YOLO

Using .mp4 video:

    python main.py --source data/2021102716333349.mp4 --backend mtcnn

Detected faces are not saved by default. To save them to `outputs/`, set the minimum number of seconds between saves (`0` saves every frame):

    python main.py --save-interval 5

From Python:

    from main import open_camera

    open_camera(cam_id=0, cap_size=(1280,720), backend='mtcnn', save_interval=5)

## Reference

1. MTCNN (https://github.com/ipazc/mtcnn)
2. OpenCV (https://opencv.org/)
3. Ultralytics YOLO (https://github.com/ultralytics/ultralytics)

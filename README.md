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

## USAGE

Using Notebook Camera (press `q` in the window to quit):

    python main.py --backend mtcnn     # MTCNN (default)
    python main.py --backend opencv    # OpenCV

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

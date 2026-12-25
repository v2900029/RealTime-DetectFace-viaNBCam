# RealTime-DetectFace-viaNBCam

Find the faces in a video.

This project was the first step of a research project: locating the faces in video footage so that later steps can work with them. It reads a video file, a laptop camera or a stream, draws a box around each face, and can save the cropped faces as images.

* Three detection methods are available: MTCNN, OpenCV Haar cascades and YOLO.
* It only finds **where** faces are. It does not identify **who** they are.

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

Using Notebook Camera (press `q` or close the window to quit):

    python main.py --backend mtcnn     # MTCNN (default)
    python main.py --backend opencv    # OpenCV
    python main.py --backend yolo --model weights/yolo-face.pt    # YOLO

Using a video file or a stream (replace with your own path or URL):

    python main.py --source path/to/video.mp4 --backend mtcnn
    python main.py --source rtsp://camera/stream --backend mtcnn

A camera or stream that delivers no frames for about 5 seconds is reported as lost. A video file ends normally.

Detected faces are not saved by default. To save them to `outputs/`, set the minimum number of seconds between saves (`0` saves every frame):

    python main.py --save-interval 5

Options:

| Option | Default | Description |
| --- | --- | --- |
| `--source` | `0` | Camera index, video file path or stream URL |
| `--backend` | `mtcnn` | `mtcnn`, `opencv` or `yolo` |
| `--model` | | YOLO face model (`.pt`), required by `--backend yolo` |
| `--width`, `--height` | `1280`, `720` | Requested camera frame size; video files keep their own size |
| `--save-interval` | | Minimum seconds between saves; faces are not saved if omitted |

Detections below a confidence of 0.90 (MTCNN) or 0.50 (YOLO) are ignored. OpenCV Haar cascades report no confidence.

From Python:

    from main import open_camera

    open_camera(cam_id=0, cap_size=(1280,720), backend='mtcnn', save_interval=5)

## Files

* `logs/YYYYMMDD.txt`: messages such as errors or the end of a video and, when faces are saved, the position and confidence of each saved face. Created in the current directory; runs on the same day are appended.
* `outputs/`: saved face images. Created in the current directory.
* `weights/haarcascade_frontalface_default.xml`: used by the OpenCV backend.
* `weights/mtcnn_weights.npy`: not used by the current code. mtcnn 1.0.0 ships the same weights.

## Tests

    pip install -r requirements-dev.txt
    python -m pytest

The tests need no camera, display or face images. YOLO tests are skipped unless `requirements-yolo.txt` is installed.

## License

This project is licensed under GPL-3.0, see [LICENSE](LICENSE). Third-party packages and models have their own licenses.

## Reference

1. MTCNN (https://github.com/ipazc/mtcnn)
2. OpenCV (https://opencv.org/)
3. Ultralytics YOLO (https://github.com/ultralytics/ultralytics)

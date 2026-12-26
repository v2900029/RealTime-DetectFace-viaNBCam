# RealTime-DetectFace-viaNBCam

Find the faces in a video.

This project was the first step of a research project: locating the faces in video footage so that later steps can work with them. It reads a video file, a laptop camera or a stream, draws a box around each face, and can export the results as a CSV file and save the cropped faces as images.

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

Download videos from the web before processing them: a URL is treated as a live stream, so its times would be wrong.

A camera or stream that delivers no frames for about 5 seconds is reported as lost. For a network stream that stalls without closing, this can take about 35 seconds. A video file ends normally.

To write every detected face to a CSV file:

    python main.py --source path/to/video.mp4 --csv faces.csv

To write **only the CSV file**, without a window or images:

    python main.py --source path/to/video.mp4 --csv faces.csv --no-display

Progress is shown in the terminal. Press Ctrl+C to stop; the results so far are kept. For long videos, `--frame-step 5` checks only every 5th frame.

### Incomplete results

The program exits with status 1, keeps the results so far, and shows the reason if:

* the video cannot be read to the end, or damaged sections were skipped,
* you stopped the video early with `q` or the close button while writing a CSV file or images (Ctrl+C exits with status 130),
* images could not be saved.

Exit status 0 does not prove that a video is undamaged:

* The end is checked against the length stated in the file. Up to 3 seconds (or a quarter of a short clip) may be missing without an error. Formats that do not state the full length, such as `.ts`, `.mpg` or recordings that were interrupted, can be cut off without an error.
* Damage in the middle is not always noticed. A warning is shown if there are no frames for 5 seconds or more, which is also normal for screen recordings of a still picture.
* Right after a damaged section, the decoder can repeat older pictures for a moment, so faces there may belong to an earlier time.

The other way round, a complete video can be reported as incomplete if its sound is more than 3 seconds longer than its picture (not for `.mp4` and `.mov`).

Face images are not saved by default. To save them to `outputs/`, set the minimum number of seconds between saves (`0` saves every frame). For video files this is the time in the video, so the same video always gives the same images:

    python main.py --source path/to/video.mp4 --save-interval 5

Options:

| Option | Default | Description |
| --- | --- | --- |
| `--source` | `0` | Camera index, video file path or stream URL |
| `--backend` | `mtcnn` | `mtcnn`, `opencv` or `yolo` |
| `--model` | | YOLO face model (`.pt`), required by `--backend yolo` |
| `--width`, `--height` | `1280`, `720` | Requested camera frame size; video files keep their own size |
| `--csv` | | Write every detected face to this CSV file, which must not exist yet |
| `--save-interval` | | Minimum seconds between saved images; no images are saved if omitted |
| `--no-display` | | Do not open a window. Requires `--csv` or `--save-interval` |
| `--frame-step` | `1` | Only check (and show) every Nth frame. Frame numbers and times still refer to the original video |

Detections below a confidence of 0.90 (MTCNN) or 0.50 (YOLO) are ignored. OpenCV Haar cascades report no confidence, and faces smaller than 50x50 pixels are ignored.

From Python:

    from main import open_camera

    open_camera(cam_id=0, cap_size=(1280,720), backend='mtcnn', save_interval=5)

## CSV columns

One row per detected face. Frames without a face, and frames skipped by `--frame-step`, have no rows. The log file records how many frames were checked.

The file is UTF-8 with a byte order mark, so that Excel shows Chinese text correctly. In Python, open it with `encoding='utf-8-sig'`; pandas needs no setting.

| Column | Description |
| --- | --- |
| `source` | Video file name without its folder, camera index or stream URL (without user name and password) |
| `frame` | Frame number, starting at 0. Frames lost through damage are not counted, so use `time_sec` to find a position in a damaged video |
| `time_sec` | Seconds from the first video frame, which can differ from a media player if the sound starts earlier; for cameras and streams, seconds since the first frame. Damaged or missing timestamps are repaired where possible; a warning names the frames where this is uncertain |
| `face` | Number of the face within the frame, starting at 1. It does not follow a person across frames |
| `x`, `y`, `width`, `height` | Face box in pixels, from the top left corner of the frame |
| `confidence` | Detection confidence, empty for `opencv` |
| `backend` | Detection method |

## Files

* `logs/YYYYMMDD.txt`: messages such as errors, a summary of each run and, when faces are saved, the position and confidence of each saved face. Created in the current directory; runs on the same day are appended.
* `outputs/`: saved face images. Created in the current directory. Images from video files are named `video-mtcnn-f000123-4.100s-1.jpg`: video name, detection method, frame number, time and face number, matching the CSV. Running the same video again, or another video with the same name, overwrites them.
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

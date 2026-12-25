import os

import cv2
import pytest

from utils.detect_face import FaceDector


class FakeCapture:
    """依序回傳 reads 中的結果 (True=有畫面)，用完後一律讀取失敗"""
    def __init__(self, frame, reads):
        self.frame, self.reads = frame, list(reads)
        self.good = 0
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        pass

    def read(self):
        if self.reads and self.reads.pop(0):
            self.good += 1
            return True, self.frame.copy()
        return False, None

    def release(self):
        self.released = True


class FakeWindow:
    def __init__(self):
        self.shown = 0
        self.loops = 0
        self.quit_after = None
        self.close_after = None
        self.closed_result = 0

    def imshow(self, name, image):
        self.shown += 1

    def waitKey(self, delay):
        # 每次迴圈都會呼叫，避免無限迴圈讓測試卡住
        self.loops += 1
        assert self.loops < 1000, 'loop did not stop'
        return ord('q') if self.quit_after is not None and self.shown >= self.quit_after else -1

    def getWindowProperty(self, name, prop):
        # opencv-python 在 Linux 上，視窗不存在時會拋出例外
        if self.shown == 0:
            raise cv2.error('no window')
        if self.close_after is not None and self.shown >= self.close_after:
            if isinstance(self.closed_result, Exception):
                raise self.closed_result
            return self.closed_result
        return 1


@pytest.fixture(autouse=True)
def window(monkeypatch):
    window = FakeWindow()
    for name in ('imshow', 'waitKey', 'getWindowProperty'):
        monkeypatch.setattr(cv2, name, getattr(window, name))
    monkeypatch.setattr(cv2, 'destroyAllWindows', lambda: None)
    return window


@pytest.fixture
def capture(monkeypatch, frame, main):
    monkeypatch.setattr(main, 'READ_TIMEOUT_SECONDS', 0.2)

    def install(reads):
        cap = FakeCapture(frame, reads)
        monkeypatch.setattr(cv2, 'VideoCapture', lambda source: cap)
        return cap
    return install


@pytest.fixture
def one_face(monkeypatch):
    face = {'box': [10, 10, 40, 40], 'backend': 'opencv', 'keypoints': None, 'confidence': None}
    monkeypatch.setattr(FaceDector, 'detecFace', lambda self, frame: [face])


def test_video_file_plays_to_the_end(main, window, video):
    main.open_camera(video, backend='opencv')
    assert window.shown == 5


def test_missing_source_raises(main):
    with pytest.raises(RuntimeError, match='Cannot open video source'):
        main.open_camera('missing.mp4', backend='opencv')


@pytest.mark.parametrize('source', [0, 'rtsp://camera/stream'])
def test_live_source_recovers_from_dropped_frames(main, window, capture, source):
    cap = capture([True, False, True, True])
    window.quit_after = 3
    main.open_camera(source, backend='opencv')
    assert cap.good == 3


def test_slow_camera_start_is_tolerated(main, window, capture):
    capture([False, False, True])
    window.quit_after = 1
    main.open_camera(0, backend='opencv')
    assert window.shown == 1


def test_lost_camera_raises_and_is_released(main, capture):
    cap = capture([True, True])
    with pytest.raises(RuntimeError, match='Lost video source'):
        main.open_camera(0, backend='opencv')
    assert cap.good == 2
    assert cap.released


def test_q_quits(main, window, capture):
    cap = capture([True] * 100)
    window.quit_after = 2
    main.open_camera(0, backend='opencv')
    assert window.shown == 2
    assert cap.released


@pytest.mark.parametrize('closed_result', [0, -1, cv2.error('no window')])
def test_closing_the_window_quits(main, window, capture, closed_result):
    capture([True] * 100)
    window.close_after, window.closed_result = 3, closed_result
    main.open_camera(0, backend='opencv')
    assert window.shown == 3


@pytest.mark.parametrize('interval, expected', [(None, 0), (0, 5), (60, 1)])
def test_save_interval(main, video, one_face, interval, expected):
    main.open_camera(video, backend='opencv', save_interval=interval)
    saved = os.listdir('outputs') if os.path.isdir('outputs') else []
    assert len(saved) == expected


def parse(main, monkeypatch, *args):
    monkeypatch.setattr('sys.argv', ['main.py', *args])
    return main.parse_args()


def test_default_arguments(main, monkeypatch):
    args = parse(main, monkeypatch)
    assert (args.source, args.backend, args.width, args.height) == ('0', 'mtcnn', 1280, 720)
    assert args.save_interval is None


def test_backend_is_case_insensitive(main, monkeypatch):
    assert parse(main, monkeypatch, '--backend', 'OpenCV').backend == 'opencv'


@pytest.mark.parametrize('args', [
    ['--backend', 'unknown'],
    ['--backend', 'yolo'],
    ['--backend', 'opencv', '--model', 'face.pt'],
    ['--save-interval', '-5'],
    ['--save-interval', 'nan'],
])
def test_invalid_arguments_are_rejected(main, monkeypatch, args):
    with pytest.raises(SystemExit) as error:
        parse(main, monkeypatch, *args)
    assert error.value.code == 2


def test_log_file_is_utf8_and_appended(run_python, tmp_path):
    code = r"import main, logging; logging.info('\u4eba\u8138\U0001f600')"
    for _ in range(2):
        # 模擬預設編碼不是 UTF-8 的系統，例如繁體中文 Windows
        result = run_python(code, PYTHONUTF8='0', LC_ALL='C', PYTHONCOERCECLOCALE='0')
        assert result.returncode == 0, result.stderr
    log, = (tmp_path / 'logs').iterdir()
    assert log.read_text(encoding='utf-8').count('\u4eba\u8138\U0001f600') == 2

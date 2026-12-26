import csv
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

    def grab(self):
        return self.read()[0]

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


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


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


def test_save_interval_uses_video_time(main, video, one_face):
    # 影片為 10 FPS，共 5 幀；結果不受處理速度影響
    main.open_camera(video, backend='opencv', save_interval=0.2)
    assert sorted(os.listdir('outputs')) == [
        'video-opencv-f000000-0.000s-1.jpg', 'video-opencv-f000002-0.200s-1.jpg', 'video-opencv-f000004-0.400s-1.jpg']


def test_csv_has_one_row_per_face(main, video, monkeypatch):
    results = iter([
        [], [{'box': [1, 2, 3, 4], 'confidence': 0.95, 'backend': 'mtcnn', 'keypoints': None},
             {'box': [5, 6, 7, 8], 'confidence': None, 'backend': 'opencv', 'keypoints': None}],
        [], [], [{'box': [9, 9, 9, 9], 'confidence': 0.5, 'backend': 'yolo', 'keypoints': None}],
    ])
    monkeypatch.setattr(FaceDector, 'detecFace', lambda self, frame: next(results))
    main.open_camera(video, backend='opencv', csv_path='faces.csv')
    assert [tuple(row.values()) for row in read_csv('faces.csv')] == [
        ('video.avi', '1', '0.100', '1', '1', '2', '3', '4', '0.95', 'mtcnn'),
        ('video.avi', '1', '0.100', '2', '5', '6', '7', '8', '', 'opencv'),
        ('video.avi', '4', '0.400', '1', '9', '9', '9', '9', '0.5', 'yolo'),
    ]
    assert not os.path.exists('outputs')


@pytest.fixture
def no_window(monkeypatch):
    def fail(*args):
        raise AssertionError('window function was called')
    for name in ('imshow', 'waitKey', 'getWindowProperty', 'destroyAllWindows'):
        monkeypatch.setattr(cv2, name, fail)


def test_csv_only_opens_no_window_and_saves_no_images(main, video, one_face, no_window, capsys):
    main.open_camera(video, backend='opencv', csv_path='faces.csv', display=False)
    assert len(read_csv('faces.csv')) == 5
    assert not os.path.exists('outputs')
    assert 'Checked 5 frames, 5 faces found' in capsys.readouterr().out


def test_progress_is_shown_without_window(main, video, one_face, no_window, monkeypatch, capsys):
    monkeypatch.setattr(main, 'PROGRESS_SECONDS', 0)
    main.open_camera(video, backend='opencv', display=False)
    assert 'Frame 2 of 5 (0.2s), 3 faces found' in capsys.readouterr().out


def test_images_can_be_saved_without_window(main, video, one_face, no_window):
    main.open_camera(video, backend='opencv', save_interval=0, display=False)
    assert len(os.listdir('outputs')) == 5


def test_lost_camera_is_reported_without_window(main, capture, one_face, no_window):
    capture([True])
    with pytest.raises(RuntimeError, match='Lost video source'):
        main.open_camera(0, backend='opencv', csv_path='faces.csv', display=False)


@pytest.mark.parametrize('step, frames', [(1, '01234'), (2, '024'), (3, '03'), (9, '0')])
@pytest.mark.parametrize('display', [True, False])
def test_frame_step_keeps_original_frame_numbers(main, window, video, one_face, step, frames, display):
    main.open_camera(video, backend='opencv', csv_path='faces.csv', display=display, frame_step=step)
    rows = read_csv('faces.csv')
    assert [row['frame'] for row in rows] == list(frames)
    assert [row['time_sec'] for row in rows] == ['0.{}00'.format(f) for f in frames]
    assert window.shown == (len(frames) if display else 0)


def test_dropped_frame_does_not_shift_the_frame_step(main, window, capture, one_face):
    capture([True, True, False, True, True, True])
    window.quit_after = 2
    main.open_camera(0, backend='opencv', csv_path='faces.csv', frame_step=3)
    assert [row['frame'] for row in read_csv('faces.csv')] == ['0', '3']


def test_lost_camera_is_detected_on_skipped_frames(main, capture, one_face):
    capture([True, True])
    with pytest.raises(RuntimeError, match='Lost video source'):
        main.open_camera(0, backend='opencv', frame_step=5)


def test_existing_csv_is_not_overwritten(main, video):
    with open('faces.csv', 'w') as f:
        f.write('earlier results')
    with pytest.raises(FileExistsError):
        main.open_camera(video, backend='opencv', csv_path='faces.csv')
    assert open('faces.csv').read() == 'earlier results'


def test_csv_keeps_results_when_the_camera_is_lost(main, capture, one_face):
    capture([True, False, True])
    with pytest.raises(RuntimeError, match='Lost video source'):
        main.open_camera(0, backend='opencv', csv_path='faces.csv')
    rows = read_csv('faces.csv')
    assert [(row['source'], row['frame']) for row in rows] == [('0', '0'), ('0', '1')]
    assert rows[0]['time_sec'] == '0.000'


@pytest.mark.parametrize('url', ['rtsp://user:secret@camera/a@b', 'rtsp://user:sec@ret@camera/a@b'])
def test_csv_does_not_contain_stream_password(main, window, capture, one_face, url):
    capture([True])
    window.quit_after = 1
    main.open_camera(url, backend='opencv', csv_path='faces.csv')
    assert read_csv('faces.csv')[0]['source'] == 'rtsp://camera/a@b'


@pytest.mark.parametrize('msec, fps, frame_index, expected', [
    (0, 10, 0, 0),
    (533, 10, 3, 0.533),  # 可變幀率：以時間戳記為準
    (0, 10, 3, 0.3),      # 沒有時間戳記
    (0, 0, 3, 0),
])
def test_video_time(main, msec, fps, frame_index, expected):
    class Capture:
        def get(self, prop):
            return {cv2.CAP_PROP_POS_MSEC: msec, cv2.CAP_PROP_FPS: fps}[prop]
    assert main.get_video_time(Capture(), frame_index) == pytest.approx(expected)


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
    ['--no-display'],
    ['--frame-step', '0'],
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

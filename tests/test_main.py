import csv
import logging
import os

import cv2
import numpy as np
import pytest

from conftest import REPO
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
    monkeypatch.setattr(main, 'READ_TIMEOUT_SECONDS', 1)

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


def test_live_time_is_seconds_since_the_first_frame(main, window, capture, one_face, monkeypatch):
    capture([True] * 3)
    window.quit_after = 3
    monkeypatch.setattr(main.time, 'monotonic', iter(range(100, 1000)).__next__)
    main.open_camera(0, backend='opencv', csv_path='faces.csv')
    times = [float(row['time_sec']) for row in read_csv('faces.csv')]
    assert 0 < times[1] < times[2]
    assert times[2] < 100


def test_csv_opens_correctly_in_excel(main, video, one_face):
    main.open_camera(video, backend='opencv', csv_path='faces.csv')
    with open('faces.csv', 'rb') as f:
        assert f.read(3) == b'\xef\xbb\xbf'


def test_csv_is_written_during_the_run(main, video, one_face, monkeypatch):
    rows_seen = []
    monkeypatch.setattr(FaceDector, 'draw_faces', lambda self, frame, faces, **kwargs: rows_seen.append(len(read_csv('faces.csv'))) or frame)
    main.open_camera(video, backend='opencv', csv_path='faces.csv')
    assert rows_seen == [1, 2, 3, 4, 5]


@pytest.mark.parametrize('path, error', [('faces.csv', FileExistsError), ('missing/faces.csv', FileNotFoundError)])
def test_csv_path_is_checked_before_loading_the_model(main, video, monkeypatch, path, error):
    open('faces.csv', 'w').close()
    monkeypatch.setattr(main, 'FaceDector', None)
    with pytest.raises(error):
        main.open_camera(video, csv_path=path)


def test_camera_size_is_requested(main, window, capture, monkeypatch):
    cap = capture([True])
    window.quit_after = 1
    requested = {}
    monkeypatch.setattr(cap, 'set', requested.__setitem__, raising=False)
    main.open_camera(0, cap_size=(640, 480), backend='opencv')
    assert requested == {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480}


def test_complete_video_is_reported_as_complete(main, video, one_face, caplog):
    assert main.open_camera(video, backend='opencv', save_interval=0) is True
    assert not [record for record in caplog.records if record.levelname != 'INFO']


def test_damaged_video_is_reported(main, one_face, caplog):
    writer = cv2.VideoWriter('full.avi', cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
    for _ in range(60):
        writer.write(np.random.default_rng(0).integers(0, 255, (120, 160, 3), np.uint8))
    writer.release()
    with open('full.avi', 'rb') as f:
        data = f.read()
    with open('damaged.avi', 'wb') as f:
        f.write(data[:len(data) // 2])
    assert main.open_camera('damaged.avi', backend='opencv', csv_path='faces.csv') is False
    assert 'may be damaged' in caplog.text
    assert 0 < len(read_csv('faces.csv')) < 60


class FakeVideo:
    """依序提供指定時間戳記的影片檔；None 代表讀取失敗"""
    def __init__(self, frame, timestamps, fps, frame_count):
        self.frame, self.timestamps = frame, iter(timestamps)
        self.properties = {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: frame_count}

    def isOpened(self):
        return True

    def set(self, *args):
        return False

    def get(self, prop):
        return self.properties.get(prop, 0)

    def grab(self):
        timestamp = next(self.timestamps, None)
        if timestamp is None:
            return False
        self.properties[cv2.CAP_PROP_POS_MSEC] = timestamp * 1000
        return True

    def read(self):
        ret = self.grab()
        return ret, self.frame if ret else None

    def release(self):
        pass


@pytest.fixture
def fake_video(monkeypatch, frame):
    def install(timestamps, fps=10, frame_count=None):
        open('fake.mkv', 'w').close()
        count = len(timestamps) if frame_count is None else frame_count
        monkeypatch.setattr(cv2, 'VideoCapture', lambda source: FakeVideo(frame, timestamps, fps, count))
        return 'fake.mkv'
    return install


@pytest.mark.parametrize('step', [1, 2])
def test_time_follows_the_timestamps(main, fake_video, one_face, step):
    source = fake_video([0, 0.1, 0.3, 0.7, 1.0])
    assert main.open_camera(source, backend='opencv', csv_path='faces.csv', frame_step=step) is True
    assert [row['time_sec'] for row in read_csv('faces.csv')] == ['0.000', '0.100', '0.300', '0.700', '1.000'][::step]


@pytest.mark.parametrize('step', [1, 2])
def test_reading_continues_after_a_damaged_section(main, fake_video, one_face, caplog, step):
    source = fake_video([0, 0.1, None, None, None, 0.5, 0.6, None, 0.8])
    assert main.open_camera(source, backend='opencv', csv_path='faces.csv', frame_step=step) is False
    assert [row['time_sec'] for row in read_csv('faces.csv')] == ['0.000', '0.100', '0.500', '0.600', '0.800'][::step]
    assert 'Damaged sections skipped: 2' in caplog.text


def test_timestamp_problems_are_shown(main, fake_video, one_face, caplog):
    source = fake_video([0, 0.1, 0.2, 9, 0.4, 0.5, 0.6, 0.7])
    assert main.open_camera(source, backend='opencv', csv_path='faces.csv') is True
    record, = [r for r in caplog.records if 'time_sec of frames 3 to 3 is wrong' in r.getMessage()]
    # 警告也要顯示在終端機
    assert record.levelno >= main.console.level


def test_images_are_still_saved_after_a_damaged_timestamp(main, fake_video, one_face):
    source = fake_video([0, 0.1, 0.2, 900, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    main.open_camera(source, backend='opencv', save_interval=0.4)
    assert sorted(name.split('-')[2] for name in os.listdir('outputs')) == ['f000000', 'f000003', 'f000004', 'f000008']


def test_long_gap_is_reported_but_accepted(main, fake_video, one_face, caplog):
    source = fake_video([0, 0.1, 25.1, 25.2])
    assert main.open_camera(source, backend='opencv') is True
    assert 'No frames for 25.0s after 0.1s' in caplog.text


@pytest.mark.parametrize('mp4_duration, complete', [(None, False), (0.4, True), (3, False)])
def test_mp4_duration_is_preferred_over_the_frame_count(main, fake_video, one_face, monkeypatch, mp4_duration, complete):
    # 剪輯過的 MP4，標示的幀數包含隱藏的幀
    source = fake_video([0, 0.1, 0.2, 0.3], frame_count=30)
    monkeypatch.setattr(main, 'read_mp4_duration', lambda path: mp4_duration)
    assert main.open_camera(source, backend='opencv') is complete


def test_video_without_readable_frames_is_reported(main, fake_video, caplog):
    assert main.open_camera(fake_video([], frame_count=0), backend='opencv', csv_path='faces.csv') is False
    assert 'No frames could be read' in caplog.text


@pytest.mark.parametrize('close', [False, True])
def test_stopping_early_while_writing_results_is_incomplete(main, window, video, one_face, caplog, monkeypatch, close):
    if close:
        visible = iter([True, False])
        monkeypatch.setattr(main, 'is_window_visible', lambda: next(visible))
    else:
        window.quit_after = 2
    assert main.open_camera(video, backend='opencv', csv_path='faces.csv') is False
    assert 'Stopped at 0.1s' in caplog.text


def test_stopping_a_preview_is_not_an_error(main, window, video, one_face):
    window.quit_after = 2
    assert main.open_camera(video, backend='opencv') is True


def test_failed_images_are_reported(main, video, one_face, caplog):
    open('outputs', 'w').close()
    assert main.open_camera(video, backend='opencv', save_interval=0) is False
    assert '5 face images could not be saved' in caplog.text


def test_run_summary_is_logged(main, video, one_face, caplog):
    with caplog.at_level(logging.INFO):
        main.open_camera(video, backend='opencv', frame_step=2)
    assert 'Checked 3 frames, 3 faces found; read 5 frames (0.400s), backend=opencv, frame_step=2' in caplog.text


# 在全新的程序中執行 main.py，只將偵測結果換成固定的人臉
RUN_MAIN = """
import runpy, sys
from utils.detect_face import FaceDector
mode = sys.argv[1]
def detect(self, frame):
    if mode == 'interrupt': raise KeyboardInterrupt
    return [{'box': [10, 10, 40, 40], 'backend': self.backend, 'keypoints': None, 'confidence': None}]
FaceDector.detecFace = detect
script = sys.argv[2]
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name='__main__')
"""


def run_main(run_python, *args, mode='detect'):
    # 若誤開視窗，cv2 會因為沒有螢幕而失敗，不會卡住測試
    return run_python(RUN_MAIN, mode, REPO / 'main.py', '--backend', 'opencv', '--no-display', *args, QT_QPA_PLATFORM='invalid')


def test_command_line_options_reach_the_program(run_python, video):
    result = run_main(run_python, '--source', video, '--csv', 'faces.csv', '--frame-step', '2', '--save-interval', '0.4')
    assert result.returncode == 0, result.stderr
    assert [row['frame'] for row in read_csv('faces.csv')] == ['0', '2', '4']
    assert len(os.listdir('outputs')) == 2


def test_incomplete_result_gives_an_error_exit_code(run_python, video):
    open('outputs', 'w').close()
    result = run_main(run_python, '--source', video, '--save-interval', '0')
    assert result.returncode == 1
    assert '5 face images could not be saved' in result.stderr


def test_error_is_written_to_the_log_file_without_password(run_python):
    result = run_main(run_python, '--source', 'http://user:secret@127.0.0.1:9/x', '--csv', 'faces.csv')
    assert result.returncode == 1
    name, = os.listdir('logs')
    with open(os.path.join('logs', name), encoding='utf-8') as f:
        log = f.read()
    for text in (log, result.stderr):
        assert "Cannot open video source: 'http://127.0.0.1:9/x'" in text
    assert 'secret' not in log


def test_ctrl_c_exits_with_130(run_python, video):
    result = run_main(run_python, '--source', video, '--csv', 'faces.csv', mode='interrupt')
    assert result.returncode == 130
    assert 'Traceback' not in result.stderr


def test_opencv_is_told_to_search_further_for_frames(run_python):
    # 畫面長時間靜止的影片需要較高的上限，且必須在載入 cv2 之前設定
    result = run_python("""
import os, sys
class Finder:
    def find_spec(self, name, path=None, target=None):
        if name == 'cv2': print('READ_ATTEMPTS', os.environ.get('OPENCV_FFMPEG_READ_ATTEMPTS'))
sys.meta_path.insert(0, Finder())
import main
""")
    assert 'READ_ATTEMPTS 1000000' in result.stdout.splitlines(), result.stderr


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

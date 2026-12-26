import logging
import os

import cv2
import numpy as np
import pytest

from conftest import REPO
from utils.detect_face import FaceDector

CASCADE = str(REPO / 'weights' / 'haarcascade_frontalface_default.xml')


@pytest.fixture
def detector():
    return FaceDector('opencv', opencv_xml_path=CASCADE)


class FakeMTCNN:
    def __init__(self, scores=()):
        self.scores = scores
        self.image = None

    def detect_faces(self, image):
        self.image = image
        return [{'box': [1, 2, 3, 4], 'confidence': score, 'keypoints': {}} for score in self.scores]


@pytest.fixture
def make_mtcnn(monkeypatch):
    def make(scores=(), **kwargs):
        fake = FakeMTCNN(scores)
        monkeypatch.setattr(FaceDector, '_FaceDector__prepare_detector', lambda self: fake)
        return FaceDector('mtcnn', **kwargs), fake
    return make


def face(box, confidence=None):
    return {'box': box, 'backend': 'opencv', 'keypoints': None, 'confidence': confidence}


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match='Unsupported backend'):
        FaceDector('unknown')


@pytest.mark.parametrize('path', [None, 'missing.xml'])
def test_missing_cascade_is_rejected(path):
    with pytest.raises(FileNotFoundError):
        FaceDector('opencv', opencv_xml_path=path)


@pytest.mark.parametrize('content', ['', 'junk', '<?xml version="1.0"?><opencv_storage><a>1</a></opencv_storage>'])
def test_invalid_cascade_is_rejected(tmp_path, content):
    (tmp_path / 'bad.xml').write_text(content)
    with pytest.raises(ValueError, match='Invalid Haar cascade file'):
        FaceDector('opencv', opencv_xml_path='bad.xml')


def test_opencv_never_opens_the_cascade_path_itself(monkeypatch):
    # OpenCV 在 Windows 上無法開啟含中文的路徑，必須由 Python 讀取
    original = cv2.CascadeClassifier

    def create(*args):
        assert args == ()
        return original()
    monkeypatch.setattr(cv2, 'CascadeClassifier', create)
    assert not FaceDector('opencv', opencv_xml_path=CASCADE).face_dector.empty()


def test_opencv_boxes_are_converted(detector, frame, monkeypatch):
    class Classifier:
        def detectMultiScale(self, image, **kwargs):
            assert image.shape == frame.shape[:2]
            return np.array([[1, 2, 30, 40], [5, 6, 70, 80]], np.int32)
    monkeypatch.setattr(detector, 'face_dector', Classifier())
    faces = detector.detecFace(frame)
    assert [[int(v) for v in f['box']] for f in faces] == [[1, 2, 30, 40], [5, 6, 70, 80]]
    assert faces[0]['confidence'] is None and faces[0]['backend'] == 'opencv'


def test_opencv_finds_no_face_in_blank_frame(detector, frame):
    assert detector.detecFace(frame) == []


def test_mtcnn_finds_no_face_in_blank_frame(frame):
    assert FaceDector('mtcnn').detecFace(frame) == []


@pytest.mark.parametrize('gpus, device', [([], 'CPU:0'), (['gpu'], 'GPU:0')])
def test_mtcnn_uses_gpu_when_available(monkeypatch, gpus, device):
    import mtcnn
    import tensorflow as tf
    monkeypatch.setattr(tf.config, 'list_physical_devices', lambda kind=None: gpus)
    monkeypatch.setattr(mtcnn, 'MTCNN', lambda device: device)
    assert FaceDector('mtcnn').face_dector == device


def test_mtcnn_receives_rgb_and_frame_is_unchanged(make_mtcnn, frame):
    detector, fake = make_mtcnn()
    frame[:] = (255, 0, 0)  # BGR 的藍色
    detector.detecFace(frame)
    assert fake.image[0, 0].tolist() == [0, 0, 255]
    assert frame[0, 0].tolist() == [255, 0, 0]


def test_low_scores_are_dropped(make_mtcnn, frame):
    detector, _ = make_mtcnn([0.75, 0.90, 0.99])
    assert [f['confidence'] for f in detector.detecFace(frame)] == [0.90, 0.99]


def test_score_threshold_can_be_changed(make_mtcnn, frame):
    detector, _ = make_mtcnn([0.75, 0.99], score_thr=0.5)
    assert len(detector.detecFace(frame)) == 2


def test_saved_image_is_the_face_region(detector, frame):
    frame[20:60, 30:80] = 255
    assert detector.save_faces(frame, [face([30, 20, 50, 40])], save_name='face', save_path='new/folder') == 1
    with open('new/folder/face-1.jpg', 'rb') as f:
        assert f.read(2) == b'\xff\xd8'  # JPEG
    image = cv2.imread('new/folder/face-1.jpg')
    assert image.shape == (40, 50, 3)
    assert image.min() > 250


def test_failed_save_is_logged_and_does_not_stop(detector, frame, caplog):
    os.mkdir('face-1.jpg')  # 同名資料夾會讓第一張無法寫入
    empty = [200, 200, 10, 10]  # 完全在畫面外，裁切後沒有內容
    with caplog.at_level(logging.INFO):
        saved = detector.save_faces(frame, [face([0, 0, 10, 10]), face(empty), face([20, 20, 10, 10])], save_name='face')
    assert saved == 1
    assert caplog.text.count('Failed to save face image') == 2
    assert caplog.text.count('bbox') == 1
    assert os.path.isfile('face-3.jpg')


def test_unusable_output_directory_is_logged(detector, frame, caplog):
    open('outputs', 'w').close()
    assert detector.save_faces(frame, [face([0, 0, 10, 10])], save_path='outputs') == 0
    assert 'Cannot create output directory' in caplog.text


@pytest.mark.parametrize('box', [
    [100, 100, 170, 170], [1100, 100, 170, 170], [1100, 0, 170, 170], [0, 0, 1280, 720],
])
@pytest.mark.parametrize('confidence', [None, 0.9])
def test_label_stays_inside_the_frame(detector, monkeypatch, box, confidence):
    labels = []
    monkeypatch.setattr(cv2, 'putText', lambda image, text, origin, *args: labels.append((text, origin)))
    detector.draw_faces(np.zeros((720, 1280, 3), np.uint8), [face(box, confidence)])
    (text, (x, y)), = labels
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.5, 1)
    assert x >= 0 and x + width <= 1280
    assert y - height >= 0 and y <= 720


def test_opencv_backend_does_not_load_other_frameworks(run_python):
    result = run_python(
        "import sys; from utils.detect_face import FaceDector; FaceDector('opencv', sys.argv[1]);"
        "print([m for m in ('tensorflow', 'mtcnn', 'torch', 'ultralytics') if m in sys.modules])", CASCADE)
    assert result.stdout.strip() == '[]', result.stderr

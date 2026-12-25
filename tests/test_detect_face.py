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
    detector.save_faces(frame, [face([30, 20, 50, 40])], save_name='face', save_path='new/folder')
    image = cv2.imread('new/folder/face-1.jpg')
    assert image.shape == (40, 50, 3)
    assert image.min() > 250


def raise_cv2_error(path, image):
    raise cv2.error('write failed')


@pytest.mark.parametrize('imwrite', [lambda path, image: False, raise_cv2_error])
def test_failed_save_is_logged_and_does_not_stop(detector, frame, monkeypatch, caplog, imwrite):
    monkeypatch.setattr(cv2, 'imwrite', imwrite)
    with caplog.at_level(logging.INFO):
        detector.save_faces(frame, [face([0, 0, 10, 10]), face([20, 20, 10, 10])])
    assert caplog.text.count('Failed to save face image') == 2
    assert 'bbox' not in caplog.text


def test_unusable_output_directory_is_logged(detector, frame, caplog):
    open('outputs', 'w').close()
    detector.save_faces(frame, [face([0, 0, 10, 10])], save_path='outputs')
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

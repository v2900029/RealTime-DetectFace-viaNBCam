import importlib.util
import os
import sys

import numpy as np
import pytest

from utils.detect_face import FaceDector

needs_ultralytics = pytest.mark.skipif(importlib.util.find_spec('ultralytics') is None,
                                       reason='requires requirements-yolo.txt')


@pytest.fixture(scope='session')
def yolo_class(tmp_path_factory):
    # 這些設定只在 import ultralytics 時讀取
    os.environ['ULTRALYTICS_SAFE_LOAD'] = '1'
    os.environ['YOLO_CONFIG_DIR'] = str(tmp_path_factory.mktemp('yolo'))
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from ultralytics import YOLO
    return YOLO


@pytest.fixture
def make_model(yolo_class, tmp_path):
    """建立未經訓練的模型檔，只用來測試載入與類別檢查"""
    def make(names, config='yolo11n.yaml'):
        model = yolo_class(config)
        model.model.names = dict(enumerate(names))
        path = tmp_path / 'model.pt'
        model.save(path)
        return path
    return make


@pytest.mark.parametrize('path', [None, 'yolo11n.pt'])
def test_missing_model_is_rejected_without_download(path):
    with pytest.raises(FileNotFoundError):
        FaceDector('yolo', yolo_model_path=path)
    assert not os.path.exists('yolo11n.pt')


def test_only_pt_files_are_accepted(tmp_path):
    (tmp_path / 'model.yaml').touch()
    with pytest.raises(ValueError, match='must be a .pt file'):
        FaceDector('yolo', yolo_model_path='model.yaml')


def test_missing_package_explains_how_to_install(tmp_path, monkeypatch):
    (tmp_path / 'model.pt').touch()
    monkeypatch.setitem(sys.modules, 'ultralytics', None)
    with pytest.raises(ImportError, match='requirements-yolo.txt'):
        FaceDector('yolo', yolo_model_path='model.pt')


@needs_ultralytics
@pytest.mark.parametrize('names, expected', [
    (['face'], [0]),
    (['FACE'], [0]),
    (['Face powder', 'Human face'], [1]),
    (['no-face', 'human_face'], [1]),
])
def test_only_face_classes_are_used(make_model, names, expected):
    assert FaceDector('yolo', yolo_model_path=make_model(names)).yolo_classes == expected


@needs_ultralytics
@pytest.mark.parametrize('names, config', [
    (['person'], 'yolo11n-pose.yaml'),
    (['license-plate'], 'yolo11n.yaml'),
    (['surface_crack', 'dent'], 'yolo11n.yaml'),
])
def test_models_without_a_face_class_are_rejected(make_model, names, config):
    with pytest.raises(ValueError, match='no face class'):
        FaceDector('yolo', yolo_model_path=make_model(names, config))


@needs_ultralytics
def test_classification_model_is_rejected(make_model):
    with pytest.raises(ValueError, match='must be a detection model'):
        FaceDector('yolo', yolo_model_path=make_model(['face'], 'yolo11n-cls.yaml'))


@needs_ultralytics
def test_damaged_model_is_rejected(yolo_class, tmp_path):
    (tmp_path / 'model.pt').write_text('not a model')
    with pytest.raises(ValueError, match='Cannot load YOLO model'):
        FaceDector('yolo', yolo_model_path='model.pt')


@needs_ultralytics
def test_detections_are_converted_to_boxes(make_model, frame, monkeypatch):
    import torch
    from ultralytics.engine.results import Results
    detector = FaceDector('yolo', yolo_model_path=make_model(['face']))
    calls = {}

    def predict(image, **kwargs):
        calls.update(kwargs)
        return [Results(image, path='', names={0: 'face'}, boxes=torch.tensor([[10.6, 20.2, 50.9, 80.4, 0.75, 0]]))]
    monkeypatch.setattr(detector.face_dector, 'predict', predict)

    found, = detector.detecFace(frame)
    assert found['box'] == [10, 20, 40, 60]
    assert found['confidence'] == pytest.approx(0.75)
    assert calls['conf'] == 0.50 and calls['classes'] == [0]


@needs_ultralytics
def test_yolo_finds_no_face_in_blank_frame(make_model):
    detector = FaceDector('yolo', yolo_model_path=make_model(['face']))
    assert detector.detecFace(np.zeros((120, 160, 3), np.uint8)) == []


@needs_ultralytics
@pytest.mark.parametrize('before, env', [
    ('', {}),
    ('', {'ULTRALYTICS_SAFE_LOAD': '0'}),
    ('from ultralytics import YOLO', {}),
], ids=['normal', 'disabled by environment', 'ultralytics imported first'])
def test_code_inside_a_model_file_is_never_run(run_python, tmp_path, before, env):
    # 內嵌的程式碼只會建立 marker 檔案
    create = ("import sys, torch, pathlib\n"
              "class Payload:\n"
              "    def __reduce__(self): return pathlib.Path.touch, (pathlib.Path(sys.argv[2]),)\n"
              "torch.save({'model': Payload()}, sys.argv[1])")
    marker = tmp_path / 'marker'
    created = run_python(create, 'model.pt', marker)
    assert created.returncode == 0, created.stderr

    load = before + "\nfrom utils.detect_face import FaceDector\nFaceDector('yolo', yolo_model_path='model.pt')"
    result = run_python(load, **env)
    assert result.returncode != 0
    assert 'Cannot load YOLO model' in result.stderr or 'without restricted loading' in result.stderr
    assert not marker.exists()

import importlib
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    # logs/ 與 outputs/ 建立在目前資料夾，測試一律在暫存資料夾執行
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def main():
    return importlib.import_module('main')


@pytest.fixture
def run_python(tmp_path):
    """在全新的 Python 程序中執行程式碼，用於測試 import 時的行為"""
    def run(code, *args, **env):
        full_env = {k: v for k, v in os.environ.items() if k not in ('ULTRALYTICS_SAFE_LOAD', 'OPENCV_FFMPEG_READ_ATTEMPTS')}
        full_env.update(PYTHONPATH=str(REPO), YOLO_CONFIG_DIR=str(tmp_path), YOLO_AUTOINSTALL='false', **env)
        return subprocess.run([sys.executable, '-c', code, *map(str, args)], env=full_env, cwd=tmp_path,
                              capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120)
    return run


@pytest.fixture
def frame():
    return np.zeros((120, 160, 3), np.uint8)


@pytest.fixture
def video(tmp_path, frame):
    """5 幀的影片檔"""
    path = str(tmp_path / 'video.avi')
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 10, (frame.shape[1], frame.shape[0]))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(frame)
    writer.release()
    return path

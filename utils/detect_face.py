import numpy as np
import cv2 
from datetime import datetime
import logging
import os
import re

class FaceDector(object):
    WINDOW_NAME = 'frame'
    SUPPORT_BACKENDS = ('opencv', 'mtcnn', 'yolo')
    # 各模型的信心值分布不同，YOLO 的分數普遍較低
    DEFAULT_SCORE_THR = {'mtcnn': 0.90, 'yolo': 0.50}
    FACE_CLASS_NAMES = ('face', 'faces', 'human face')

    def __init__(self, backend, opencv_xml_path=None, score_thr=None, yolo_model_path=None):
        self.backend = backend.lower()
        if self.backend not in self.SUPPORT_BACKENDS:
            raise ValueError('Unsupported backend: {!r}, choose from {}'.format(backend, self.SUPPORT_BACKENDS))
        self.opencv_xml_path = opencv_xml_path
        self.yolo_model_path = yolo_model_path
        self.score_thr = self.DEFAULT_SCORE_THR.get(self.backend) if score_thr is None else score_thr
        self.face_dector = self.__prepare_detector()
        self.start_time = datetime.now()
        self.fps_idx = 0
        self.fps = 0

    def __prepare_detector(self):
        if self.backend == 'opencv':
            face_dector = self.__prepare_cascade()
        elif self.backend == 'mtcnn':
            # 各 backend 的大型套件只在使用時才載入
            import tensorflow as tf
            from mtcnn import MTCNN
            # mtcnn 預設固定使用 CPU，有 GPU 時需明確指定
            device = 'GPU:0' if tf.config.list_physical_devices('GPU') else 'CPU:0'
            face_dector = MTCNN(device=device)
        elif self.backend == 'yolo':
            face_dector = self.__prepare_yolo()
        return face_dector

    def __prepare_cascade(self):
        if self.opencv_xml_path is None or not os.path.isfile(self.opencv_xml_path):
            raise FileNotFoundError('Haar cascade file not found: {}'.format(self.opencv_xml_path))
        # 由 Python 讀取檔案，避免 OpenCV 在 Windows 上無法開啟含中文的路徑
        with open(self.opencv_xml_path, encoding='utf-8', errors='replace') as f:
            xml = f.read()
        classifier = cv2.CascadeClassifier()
        try:
            storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            loaded = classifier.read(storage.getFirstTopLevelNode())
        except (cv2.error, SystemError):
            loaded = False
        if not loaded:
            raise ValueError('Invalid Haar cascade file: {}'.format(self.opencv_xml_path))
        return classifier

    def __prepare_yolo(self):
        # 先確認檔案存在並使用絕對路徑，否則 ultralytics 會嘗試自動下載同名的官方模型
        path = None if self.yolo_model_path is None else os.path.abspath(str(self.yolo_model_path))
        if path is None or not os.path.isfile(path):
            raise FileNotFoundError('YOLO face model not found: {}'.format(self.yolo_model_path))
        if not path.lower().endswith('.pt'):
            raise ValueError('YOLO model must be a .pt file: {}'.format(path))
        # .pt 檔可能夾帶程式碼，只允許載入已知的模型類別；ultralytics 只在 import 時讀取此設定
        os.environ['ULTRALYTICS_SAFE_LOAD'] = '1'
        try:
            from ultralytics import YOLO
            from ultralytics.utils import SAFE_LOAD
        except ImportError as e:
            raise ImportError('The yolo backend needs extra packages: pip install -r requirements-yolo.txt') from e
        if not SAFE_LOAD:
            raise RuntimeError('ultralytics was imported before FaceDector without restricted loading; '
                               'create FaceDector first or set ULTRALYTICS_SAFE_LOAD=1')

        try:
            model = YOLO(path)
        except TypeError as e:
            raise ValueError('Cannot load YOLO model (damaged or unsupported .pt file): {}'.format(path)) from e
        if model.task not in ('detect', 'pose'):
            raise ValueError('YOLO model must be a detection model, got: {}'.format(model.task))
        # 只接受明確命名為人臉的類別，否則官方模型會把整個人或物品誤標為人臉
        self.yolo_classes = [i for i, name in model.names.items()
                             if re.sub(r'[\s_-]+', ' ', str(name)).strip().lower() in self.FACE_CLASS_NAMES]
        if not self.yolo_classes:
            raise ValueError('YOLO model has no face class: {}, classes: {}'.format(path, list(model.names.values())[:10]))
        # 首次推論會初始化模型，先執行一次以免拉低 FPS
        model.predict(np.zeros((640, 640, 3), np.uint8), conf=self.score_thr, classes=self.yolo_classes, verbose=False)
        return model

    def __encode_detection(self, detections):
        faces = []
        if self.backend == 'opencv':
            for (x, y, w, h) in detections:
                face = {'box': [x, y, w, h], 'backend': self.backend, 'keypoints': None, 'confidence': None}
                faces.append(face)
        elif self.backend == 'mtcnn':
            for face in detections:
                # 在此統一過濾低信心值，讓畫框與存檔的結果一致
                if face['confidence'] >= self.score_thr:
                    face['backend'] = self.backend
                    faces.append(face)
        elif self.backend == 'yolo':
            for (x1, y1, x2, y2), score in zip(detections.xyxy.int().tolist(), detections.conf.tolist()):
                face = {'box': [x1, y1, x2-x1, y2-y1], 'backend': self.backend, 'keypoints': None, 'confidence': score}
                faces.append(face)
        else:
            faces = None
        return faces

    def _update_log(self, face_index, detection, filename, verbose=0):
        x, y, w, h = detection["box"]
        if verbose == 1:
            logging.info("--------------------------------------------")
            logging.info("Face {}{}:".format(filename, face_index))
            logging.info("\tbbox: (x, y, w, h) = ({0}, {1}, {2}, {3})".format(x, y, w, h))
            if detection["confidence"] is not None:
                logging.info("\tconfidence: {:.3f}".format(detection["confidence"]))

    def detecFace(self, frame, scale_factor=1.2, min_neighbors=5, min_size=(50,50)):
        self.fps_idx+=1
        if self.backend == 'opencv':
            input_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # BGR to gray image
            detections = self.face_dector.detectMultiScale(input_img,
                                                        scaleFactor = scale_factor,
                                                        minNeighbors = min_neighbors,
                                                        minSize = min_size,
                                                        flags = cv2.CASCADE_SCALE_IMAGE)
            faces = self.__encode_detection(detections)
        elif self.backend == 'mtcnn':
            # OpenCV 影像為 BGR，MTCNN 需要 RGB
            detections = self.face_dector.detect_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = self.__encode_detection(detections)
        elif self.backend == 'yolo':
            # ultralytics 接受 BGR 影像，會自行轉換
            detections = self.face_dector.predict(frame, conf=self.score_thr, classes=self.yolo_classes, verbose=False)[0].boxes
            faces = self.__encode_detection(detections)
        
        return faces                

    @staticmethod
    def _write_face(path, image):
        # 不使用 cv2.imwrite，因為它在 Windows 上無法處理中文檔名
        # 存檔失敗只記錄錯誤，不中斷即時偵測
        try:
            _, data = cv2.imencode('.jpg', image)
            with open(path, 'wb') as f:
                f.write(data)
        except (cv2.error, OSError) as e:
            logging.error('Failed to save face image: {} ({})'.format(path, str(e).strip()))
            return False
        return True

    def save_faces(self, frame, faces, save_name='output', save_path='./', verbose=1):
        """儲存每張人臉，回傳成功儲存的張數"""
        face_index=0
        saved = 0
        try:
            os.makedirs(save_path, exist_ok=True)
        except OSError as e:
            logging.error('Cannot create output directory: {}'.format(e))
            return saved
        for detection in faces:
            face_index += 1
            x, y, w, h = detection["box"]
            detected_face = frame[int(y):int(y+h), int(x):int(x+w)]
            if self._write_face(os.path.join(save_path, '{}-{:d}.jpg'.format(save_name, face_index)), detected_face):
                saved += 1
                self._update_log(face_index=face_index, detection=detection, filename=save_name, verbose=verbose)
        return saved

    def draw_faces(self, frame, faces, fontScale=0.5, lineColor=(0,255,255)):
        # Draw a rectangle around the faces
        for detections in faces:
            # get coordinates
            (x, y, w, h) = detections['box']
            cv2.rectangle(frame, (x, y), (x+w, y+h), lineColor, 2)
            if detections['confidence'] is not None:
                wh_text = 'Face: ({0},{1}), score={2:.2f}'.format(w,h,detections['confidence'])
            else:
                wh_text = 'Face: ({0},{1}), score={2}'.format(w,h,detections['confidence'])
            # 標籤預設在框的右上角，超出畫面時往內移
            (text_w, text_h), _ = cv2.getTextSize(wh_text, cv2.FONT_HERSHEY_COMPLEX_SMALL, fontScale, 1)
            text_x = max(0, min(x+w, frame.shape[1]-text_w))
            text_y = max(y, text_h)
            cv2.putText(frame, wh_text, (text_x, text_y), cv2.FONT_HERSHEY_COMPLEX_SMALL,  fontScale, lineColor, 1, cv2.LINE_AA)
        return frame
    
    def update_fps(self):
        # Calculate frames per second 
        self.fps = int(self.fps_idx / (datetime.now()-self.start_time).total_seconds() )

    def show_image(self, frame, with_fps=True, fontScale=0.5, lineColor=(0,255,255)):
        if with_fps:
            fps_text = 'FPS: {0}'.format(self.fps)
            cv2.putText(frame, fps_text, (10, 20), cv2.FONT_HERSHEY_COMPLEX_SMALL,  fontScale, lineColor, 1, cv2.LINE_AA)
            cv2.imshow(self.WINDOW_NAME, frame)
        else:
            cv2.imshow(self.WINDOW_NAME, frame)

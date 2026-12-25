import numpy as np
import cv2 
from datetime import datetime
from mtcnn import MTCNN
import logging
import os
import tensorflow as tf

class FaceDector(object):
    SUPPORT_BACKENDS = ('opencv', 'mtcnn')

    def __init__(self, backend, opencv_xml_path=None, score_thr=0.90):
        self.backend = backend.lower()
        if self.backend not in self.SUPPORT_BACKENDS:
            raise ValueError('Unsupported backend: {!r}, choose from {}'.format(backend, self.SUPPORT_BACKENDS))
        self.opencv_xml_path = opencv_xml_path
        self.face_dector = self.__prepare_detector()
        self.score_thr = score_thr
        self.start_time = datetime.now()
        self.fps_idx = 0
        self.fps = 0

    def __prepare_detector(self):
        if self.backend == 'opencv':
            if self.opencv_xml_path is None or not os.path.isfile(self.opencv_xml_path):
                raise FileNotFoundError('Haar cascade file not found: {}'.format(self.opencv_xml_path))
            face_dector = cv2.CascadeClassifier(self.opencv_xml_path)
            if face_dector.empty():
                raise ValueError('Invalid Haar cascade file: {}'.format(self.opencv_xml_path))
        elif self.backend == 'mtcnn':
            # mtcnn 預設固定使用 CPU，有 GPU 時需明確指定
            device = 'GPU:0' if tf.config.list_physical_devices('GPU') else 'CPU:0'
            face_dector = MTCNN(device=device)
        return face_dector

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
        else:
            faces = None
        return faces

    def _update_log(self, face_index, detection, filename, verbose=0):
        x, y, w, h = detection["box"]
        if self.backend =='opencv' and verbose == 1:
            logging.info("--------------------------------------------")
            logging.info("Face {}{}:".format(filename, face_index))
            logging.info("\tbbox: (x, y, w, h) = ({0}, {1}, {2}, {3})".format(x, y, w, h))
        elif self.backend =='mtcnn' and verbose == 1:
            logging.info("--------------------------------------------")
            logging.info("Face {}{}:".format(filename, face_index))
            logging.info("\tbbox: (x, y, w, h) = ({0}, {1}, {2}, {3})".format(x, y, w, h))
            logging.info("\tconfidence: {:.3f}".format(detection["confidence"]))     

    def detecFace(self, frame, scale_factor=1.2, min_neighbors=5, min_size=(50,50)):
        self.fps_idx+=1
        if self.backend == 'opencv':
            input_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # RGB to gray image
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
        
        return faces                

    @staticmethod
    def _write_face(path, image):
        # 存檔失敗只記錄錯誤，不中斷即時偵測；cv2.imwrite 失敗時可能回傳 False 或拋出例外
        try:
            saved = cv2.imwrite(path, image)
        except cv2.error:
            saved = False
        if not saved:
            logging.error('Failed to save face image: {}'.format(path))
        return saved

    def save_faces(self, frame, faces, save_name='output', save_path='./', verbose=1):
        face_index=0
        try:
            os.makedirs(save_path, exist_ok=True)
        except OSError as e:
            logging.error('Cannot create output directory: {}'.format(e))
            return
        for detection in faces:
            face_index += 1
            x, y, w, h = detection["box"]
            detected_face = frame[int(y):int(y+h), int(x):int(x+w)]
            if self._write_face(os.path.join(save_path, '{}-{:d}.jpg'.format(save_name, face_index)), detected_face):
                self._update_log(face_index=face_index, detection=detection, filename=save_name, verbose=verbose)

    def draw_faces(self, frame, faces, fontScale=0.5, lineColor=(0,255,255)):
        # Draw a rectangle around the faces
        for detections in faces:
            # get coordinates
            (x, y, w, h) = detections['box']
            cv2.rectangle(frame, (x, y), (x+w, y+h), lineColor, 2)
            if self.backend == 'mtcnn':
                wh_text = 'Face: ({0},{1}), score={2:.2f}'.format(w,h,detections['confidence'])
            else:
                wh_text = 'Face: ({0},{1}), score={2}'.format(w,h,detections['confidence'])
            cv2.putText(frame, wh_text, (x+w, y), cv2.FONT_HERSHEY_COMPLEX_SMALL,  fontScale, lineColor, 1, cv2.LINE_AA)
        return frame
    
    def update_fps(self):
        # Calculate frames per second 
        self.fps = int(self.fps_idx / (datetime.now()-self.start_time).total_seconds() )

    def show_image(self, frame, with_fps=True, fontScale=0.5, lineColor=(0,255,255)):
        if with_fps:
            fps_text = 'FPS: {0}'.format(self.fps)
            cv2.putText(frame, fps_text, (10, 20), cv2.FONT_HERSHEY_COMPLEX_SMALL,  fontScale, lineColor, 1, cv2.LINE_AA)
            cv2.imshow('frame', frame)
        else:
            cv2.imshow('frame', frame)

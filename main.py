import argparse
import cv2 
from datetime import datetime
from utils.detect_face import FaceDector
import logging
import os
import time

os.makedirs('logs', exist_ok=True)
logging.basicConfig(level=logging.INFO, filename='logs/{}.txt'.format(datetime.now().strftime('%Y%m%d')), filemode='a',
	                    format='[%(asctime)s %(levelname)-8s] %(message)s',
	                    datefmt='%Y%m%d %H:%M:%S',)
# 錯誤訊息除了寫入 log 檔，也顯示在終端機
console = logging.StreamHandler()
console.setLevel(logging.ERROR)
logging.getLogger().addHandler(console)


# 攝影機或串流偶爾會掉幀，持續讀取失敗超過此秒數才視為斷線
READ_TIMEOUT_SECONDS = 5


def open_camera(cam_id=0, cap_size=(1280,720), backend='mtcnn', save_interval=None, yolo_model_path=None):
    """
    save_interval: 儲存人臉圖片的最小間隔秒數；None 表示不儲存，0 表示每一幀都儲存
    yolo_model_path: YOLO 人臉模型 (.pt) 的路徑，僅 backend='yolo' 時需要
    """
    face_detector = FaceDector(backend=backend, opencv_xml_path='weights/haarcascade_frontalface_default.xml', yolo_model_path=yolo_model_path)
    camera_name='output'
    # 開啟攝影機 (整數編號) 或影片檔 (路徑)
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Cannot open video source: {!r}'.format(cam_id))

    try:
        # 設定影像的尺寸大小
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_size[1])

        # 影片檔讀取失敗代表播放完畢；其餘來源 (攝影機、串流) 則需重試
        is_file = isinstance(cam_id, str) and os.path.isfile(cam_id)
        failing_since = None
        last_saved = None
        # 不把開啟攝影機的時間計入 FPS
        face_detector.start_time = datetime.now()

        while(True):
            # 從攝影機擷取一張影像
            ret, frame = cap.read()
            if ret:
                failing_since = None
                # timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                faces = face_detector.detecFace(frame)
                now = time.monotonic()
                if faces and save_interval is not None and (last_saved is None or now - last_saved >= save_interval):
                    face_detector.save_faces(frame, faces, save_name='{0}-{1}'.format(camera_name, datetime.now().strftime('%Y%m%d %H-%M-%S.%f')[:-3]), save_path='./outputs/', verbose=1)
                    last_saved = now
                frame = face_detector.draw_faces(frame, faces, fontScale=0.5, lineColor=(0,255,255))
                # show cap frame with fps
                face_detector.update_fps()
                face_detector.show_image(frame, with_fps=True, fontScale=0.5, lineColor=(0,255,255))
            elif is_file:
                logging.info('End of video: {!r}'.format(cam_id))
                break
            elif failing_since is None:
                failing_since = time.monotonic()
            elif time.monotonic() - failing_since >= READ_TIMEOUT_SECONDS:
                raise RuntimeError('Lost video source: {!r}'.format(cam_id))
            else:
                time.sleep(0.05)

            if face_detector.fps_idx>=1024:
                face_detector.start_time = datetime.now()
                face_detector.fps_idx=0

            # 若按下 q 鍵則離開迴圈
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Release the camera
        cap.release()
        # Close all OpenCV windows
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description='Real-time face detection')
    parser.add_argument('--source', default='0', help='camera index or video file path (default: 0)')
    parser.add_argument('--backend', default='mtcnn', type=str.lower, choices=FaceDector.SUPPORT_BACKENDS)
    parser.add_argument('--model', default=None, metavar='PATH', help='YOLO face model (.pt), required by --backend yolo')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--save-interval', type=float, default=None, metavar='SECONDS',
                        help='save detected faces to outputs/ at most once every SECONDS; 0 saves every frame (default: do not save)')
    args = parser.parse_args()
    if args.backend == 'yolo' and args.model is None:
        parser.error('--backend yolo requires --model')
    if args.backend != 'yolo' and args.model is not None:
        parser.error('--model can only be used with --backend yolo')
    return args


if __name__ == '__main__':
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    open_camera(cam_id=source, cap_size=(args.width, args.height), backend=args.backend, save_interval=args.save_interval, yolo_model_path=args.model)

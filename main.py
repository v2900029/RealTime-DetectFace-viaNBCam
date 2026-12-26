import argparse
import csv
import os
# OpenCV 預設只往後找 4096 個封包，畫面長時間靜止或多音軌的影片會提早中斷；必須在 import cv2 之前設定
os.environ.setdefault('OPENCV_FFMPEG_READ_ATTEMPTS', '1000000')
import cv2 
from datetime import datetime
from utils.detect_face import FaceDector
from utils.video import VideoClock, find_missing_part, read_mp4_duration
import logging
import re
import sys
import time

os.makedirs('logs', exist_ok=True)
logging.basicConfig(level=logging.INFO, filename='logs/{}.txt'.format(datetime.now().strftime('%Y%m%d')), filemode='a', encoding='utf-8',
	                    format='[%(asctime)s %(levelname)-8s] %(message)s',
	                    datefmt='%Y%m%d %H:%M:%S',)
# 警告與錯誤訊息除了寫入 log 檔，也顯示在終端機
console = logging.StreamHandler()
console.setLevel(logging.WARNING)
logging.getLogger().addHandler(console)


# 攝影機或串流偶爾會掉幀，持續讀取失敗超過此秒數才視為斷線
READ_TIMEOUT_SECONDS = 5

# 影片檔讀取失敗後最多再試幾次；損壞的片段之後可能還有正常的畫面
READ_RETRIES = 10000

# 影片中相鄰兩幀相隔超過此秒數時提出警告
GAP_SECONDS = 5

# 不開視窗時，每隔幾秒在終端機顯示一次進度
PROGRESS_SECONDS = 10

# 內建模型以程式所在位置為準，從其他資料夾執行也能找到
HAAR_CASCADE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'haarcascade_frontalface_default.xml')

CSV_COLUMNS = ('source', 'frame', 'time_sec', 'face', 'x', 'y', 'width', 'height', 'confidence', 'backend')


def is_window_visible():
    # 視窗不存在時，有些平台回傳 0 或 -1，有些則拋出例外
    try:
        return cv2.getWindowProperty(FaceDector.WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def check_csv_path(path):
    # 在載入模型之前先檢查，避免等待後才發現無法寫入
    if os.path.exists(path):
        raise FileExistsError('CSV file already exists: {}'.format(path))
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        raise FileNotFoundError('Folder for the CSV file does not exist: {}'.format(folder))


def create_csv(path):
    # 使用 'x' 模式，避免覆蓋先前的結果；utf-8-sig 讓 Excel 能正確顯示中文
    csv_file = open(path, 'x', newline='', encoding='utf-8-sig')
    csv.writer(csv_file).writerow(CSV_COLUMNS)
    return csv_file


def write_faces(csv_file, source_name, frame_index, frame_time, faces):
    writer = csv.writer(csv_file)
    for face_index, face in enumerate(faces, start=1):
        writer.writerow([source_name, frame_index, '{:.3f}'.format(frame_time), face_index,
                         *face['box'], face['confidence'], face['backend']])
    # 每一幀都寫入磁碟，中途停止時仍保留已處理的結果
    csv_file.flush()


def open_camera(cam_id=0, cap_size=(1280,720), backend='mtcnn', save_interval=None, yolo_model_path=None, csv_path=None,
                display=True, frame_step=1):
    """
    save_interval: 儲存人臉圖片的最小間隔秒數 (影片檔以影片時間計算)；None 表示不儲存，0 表示每一幀都儲存
    yolo_model_path: YOLO 人臉模型 (.pt) 的路徑，僅 backend='yolo' 時需要
    csv_path: 將每一幀偵測到的人臉寫入此 CSV 檔；檔案已存在時會報錯
    display: 是否開啟視窗顯示畫面；False 時改在終端機顯示進度
    frame_step: 每隔幾幀偵測一次；1 表示每一幀都偵測
    回傳 True 表示結果完整；影片沒有讀完、有損壞的片段、中途停止或有圖片存檔失敗時回傳 False，原因會寫入 log 並顯示在終端機
    """
    if csv_path is not None:
        check_csv_path(csv_path)
    is_file = isinstance(cam_id, str) and os.path.isfile(cam_id)
    # 串流網址可能含有帳號密碼，不寫入結果與 log
    source_name = os.path.basename(cam_id) if is_file else re.sub(r'//[^/]*@', '//', str(cam_id))
    face_detector = FaceDector(backend=backend, opencv_xml_path=HAAR_CASCADE_PATH, yolo_model_path=yolo_model_path)
    # 開啟攝影機 (整數編號) 或影片檔 (路徑)
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Cannot open video source: {!r}'.format(cam_id if is_file else source_name))

    csv_file = None
    checked_frames = 0
    found_faces = 0
    failed_images = 0
    interruptions = 0
    stopped = False
    frame_index = -1
    frame_time = 0.0
    complete = True
    try:
        if csv_path is not None:
            csv_file = create_csv(csv_path)

        # 設定影像的尺寸大小
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_size[1])

        live_start = None
        failing_since = None
        last_saved = None
        window_opened = False
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
        fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0
        clock = VideoClock(fps)
        last_progress = time.monotonic()
        # 不把開啟攝影機的時間計入 FPS
        face_detector.start_time = datetime.now()

        while(True):
            # 從攝影機擷取一張影像；略過的幀只前進、不取出影像，速度較快
            skip = (frame_index + 1) % frame_step != 0
            ret, frame = (cap.grab(), None) if skip else cap.read()
            if not ret and is_file:
                # 遇到損壞的片段也會讀取失敗，再試多次仍失敗才視為播放完畢
                for _ in range(READ_RETRIES):
                    ret, frame = (cap.grab(), None) if skip else cap.read()
                    if ret:
                        interruptions += 1
                        break
            if ret:
                failing_since = None
                frame_index += 1
                if is_file:
                    frame_time = clock.tick(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                    if clock.problem is not None:
                        logging.warning('{}: {!r}'.format(clock.problem, cam_id))
                else:
                    live_start = time.monotonic() if live_start is None else live_start
                    frame_time = time.monotonic() - live_start
                if skip:
                    continue

                faces = face_detector.detecFace(frame)
                checked_frames += 1
                found_faces += len(faces)
                if csv_file is not None:
                    write_faces(csv_file, source_name, frame_index, frame_time, faces)
                # 容許極小的浮點數誤差，否則間隔剛好相等時會漏存；時間若因修正而倒退也要儲存
                if faces and save_interval is not None and (last_saved is None or not 0 <= frame_time - last_saved < save_interval - 1e-6):
                    if is_file:
                        save_name = '{}-{}-f{:06d}-{:.3f}s'.format(os.path.splitext(source_name)[0], face_detector.backend, frame_index, frame_time)
                    else:
                        save_name = 'camera-{}-{}-f{:06d}'.format(face_detector.backend, datetime.now().strftime('%Y%m%d %H-%M-%S.%f'), frame_index)
                    failed_images += len(faces) - face_detector.save_faces(frame, faces, save_name=save_name, save_path='./outputs/', verbose=1)
                    last_saved = frame_time
                if display:
                    frame = face_detector.draw_faces(frame, faces, fontScale=0.5, lineColor=(0,255,255))
                    # show cap frame with fps
                    face_detector.update_fps()
                    face_detector.show_image(frame, with_fps=True, fontScale=0.5, lineColor=(0,255,255))
                elif time.monotonic() - last_progress >= PROGRESS_SECONDS:
                    last_progress = time.monotonic()
                    total = ' of {}'.format(frame_count) if frame_count > 0 else ''
                    print('Frame {}{} ({:.1f}s), {} faces found'.format(frame_index, total, frame_time, found_faces), flush=True)
            elif is_file:
                logging.info('End of video: {!r}'.format(cam_id))
                problem = None
                if frame_index < 0:
                    problem = 'No frames could be read; the video may be damaged'
                elif frame_index + 1 < frame_count and fps > 0:
                    problem = find_missing_part(frame_time, read_mp4_duration(cam_id) or frame_count / fps, fps)
                if problem is not None:
                    complete = False
                    logging.error('{}: {!r}'.format(problem, cam_id))
                break
            elif failing_since is None:
                failing_since = time.monotonic()
            elif time.monotonic() - failing_since >= READ_TIMEOUT_SECONDS:
                raise RuntimeError('Lost video source: {!r}'.format(source_name))
            else:
                time.sleep(0.05)

            if face_detector.fps_idx>=1024:
                face_detector.start_time = datetime.now()
                face_detector.fps_idx=0

            if not display:
                continue

            # 若按下 q 鍵則離開迴圈
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stopped = True
                break

            # 視窗曾經開啟、現在卻不可見，表示使用者按了關閉鈕
            if is_window_visible():
                window_opened = True
            elif window_opened:
                stopped = True
                break
    finally:
        # Release the camera
        cap.release()
        if display:
            # Close all OpenCV windows
            cv2.destroyAllWindows()
        summary = 'Checked {} frames, {} faces found'.format(checked_frames, found_faces)
        logging.info('{}; read {} frames ({:.3f}s), backend={}, frame_step={}'.format(
            summary, frame_index + 1, frame_time, face_detector.backend, frame_step))
        if not display:
            print(summary, flush=True)
        # 磁碟已滿時關閉檔案也會出錯，因此放在最後
        if csv_file is not None:
            csv_file.close()

    if interruptions > 0:
        complete = False
        logging.error('Damaged sections skipped: {}; frame numbers after them are too low: {!r}'.format(interruptions, cam_id))
    gap, gap_start = clock.largest_gap()
    if gap >= GAP_SECONDS:
        logging.warning('No frames for {:.1f}s after {:.1f}s; a part may be missing, or the picture did not change: {!r}'.format(gap, gap_start, cam_id))
    if stopped and is_file and (csv_path is not None or save_interval is not None):
        complete = False
        logging.warning('Stopped at {:.1f}s, before the end of the video: {!r}'.format(frame_time, cam_id))
    if failed_images > 0:
        complete = False
        logging.error('{} face images could not be saved'.format(failed_images))
    return complete


def non_negative_float(text):
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError('must be 0 or greater: {}'.format(text))
    return value


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be 1 or greater: {}'.format(text))
    return value


def parse_args():
    parser = argparse.ArgumentParser(description='Real-time face detection')
    parser.add_argument('--source', default='0', help='camera index, video file path or stream URL (default: 0)')
    parser.add_argument('--backend', default='mtcnn', type=str.lower, choices=FaceDector.SUPPORT_BACKENDS,
                        help='face detection method (default: mtcnn)')
    parser.add_argument('--model', default=None, metavar='PATH', help='YOLO face model (.pt), required by --backend yolo')
    parser.add_argument('--width', type=int, default=1280, help='requested camera frame width (default: 1280)')
    parser.add_argument('--height', type=int, default=720, help='requested camera frame height (default: 720)')
    parser.add_argument('--save-interval', type=non_negative_float, default=None, metavar='SECONDS',
                        help='save detected faces to outputs/ at most once every SECONDS; 0 saves every frame (default: do not save); video files use the time in the video')
    parser.add_argument('--csv', default=None, metavar='PATH', help='write every detected face to a new CSV file')
    parser.add_argument('--no-display', action='store_true', help='do not open a window; requires --csv or --save-interval')
    parser.add_argument('--frame-step', type=positive_int, default=1, metavar='N', help='only check every Nth frame (default: 1, every frame)')
    args = parser.parse_args()
    if args.backend == 'yolo' and args.model is None:
        parser.error('--backend yolo requires --model')
    if args.backend != 'yolo' and args.model is not None:
        parser.error('--model can only be used with --backend yolo')
    if args.no_display and args.csv is None and args.save_interval is None:
        parser.error('--no-display requires --csv or --save-interval, otherwise there is no output')
    return args


if __name__ == '__main__':
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    try:
        complete = open_camera(cam_id=source, cap_size=(args.width, args.height), backend=args.backend, save_interval=args.save_interval,
                               yolo_model_path=args.model, csv_path=args.csv, display=not args.no_display, frame_step=args.frame_step)
    except KeyboardInterrupt:
        # 以 Ctrl+C 停止，已處理的結果仍會保留
        sys.exit(130)
    except Exception:
        # 同時寫入 log 檔與終端機
        logging.exception('Stopped by an error')
        sys.exit(1)
    # 結果不完整時以錯誤狀態結束，讓批次處理能夠察覺
    sys.exit(0 if complete else 1)

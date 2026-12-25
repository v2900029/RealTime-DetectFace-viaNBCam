# RealTime-DetectFace-viaNBCam

Real-time Face Detection using Laptop camera

## Requirements

* Python 3.13
* tensorflow == 2.22.1
* mtcnn == 1.0.0
* opencv-python == 4.14.0.94 (OpenCV 5 no longer ships `CascadeClassifier`)

Install:

    pip install -r requirements.txt

## USAGE

The following example illustrates the ease of use of this package:

Import packges:

    import cv2 
    from datetime import datetime
    from utils.detect_face import FaceDector

Using Notebook Camera:

    open_camera(cam_id=0, cap_size=(1280,720), backend='mtcnn') # MTCNN
    open_camera(cam_id=0, cap_size=(1280,720), backend='opencv') # OpenCV

Using .mp4 video:

    open_camera(cam_id='data/2021102716333349.mp4', cap_size=(1280,720), backend='mtcnn') # MTCNN
    open_camera(cam_id='data/2021102716333349.mp4', cap_size=(1280,720), backend='mtcnn') # OpenCV


## Reference

1. MTCNN (https://github.com/ipazc/mtcnn)
2. OpenCV (https://opencv.org/)

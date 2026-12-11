# USAGE
# python detect_mask_video.py
# Press "q" in the video window to quit.

import argparse
import os
import shutil
import tempfile
import time

import cv2
import imutils
import numpy as np
from imutils.video import VideoStream
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array


def load_mask_model(path):
    """Load the .model file (it is really an HDF5 file)."""
    try:
        return load_model(path, compile=False)
    except Exception:
        # Newer Keras (3.x) refuses the ".model" extension, so load a ".h5" copy
        tmp = os.path.join(tempfile.gettempdir(), "mask_detector_copy.h5")
        shutil.copyfile(path, tmp)
        return load_model(tmp, compile=False)


def detect_and_predict_mask(frame, faceNet, maskNet, min_conf):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    faceNet.setInput(blob)
    detections = faceNet.forward()

    faces, locs, preds = [], [], []

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > min_conf:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

            face = frame[startY:endY, startX:endX]
            if face.size == 0:          # skip empty crops
                continue
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            faces.append(face)
            locs.append((startX, startY, endX, endY))

    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32, verbose=0)

    return (locs, preds)


ap = argparse.ArgumentParser()
ap.add_argument("-f", "--face", type=str, default="face_detector",
                help="path to face detector model directory")
ap.add_argument("-m", "--model", type=str, default="mask_detector.model",
                help="path to trained face mask detector model")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
                help="minimum probability to filter weak detections")
ap.add_argument("-s", "--source", type=int, default=0,
                help="webcam index (0 = default camera, try 1 if black screen)")
args = vars(ap.parse_args())

print("[INFO] loading face detector model...")
prototxtPath = os.path.sep.join([args["face"], "deploy.prototxt"])
weightsPath = os.path.sep.join([args["face"],
                                "res10_300x300_ssd_iter_140000.caffemodel"])
faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)

print("[INFO] loading face mask detector model...")
maskNet = load_mask_model(args["model"])

print("[INFO] starting video stream...")
vs = VideoStream(src=args["source"]).start()
time.sleep(2.0)

while True:
    frame = vs.read()
    if frame is None:
        print("[ERROR] cannot read from camera. Try: python detect_mask_video.py -s 1")
        break
    frame = imutils.resize(frame, width=400)

    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet,
                                            args["confidence"])

    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred

        if mask > withoutMask:
            text, color = "Mask: You are allowed", (0, 255, 0)
        else:
            text, color = "No Mask: You are not allowed", (0, 0, 255)

        cv2.putText(frame, text, (startX, max(15, startY - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cv2.destroyAllWindows()
vs.stop()          # VideoStream has stop(), not release()

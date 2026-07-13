"""
webcam_predict.py
Real-time glasses detection from a webcam feed.

Pipeline:
    1. Capture frame from webcam (OpenCV)
    2. Detect face(s) using Haar Cascade
    3. Crop + preprocess the face region
    4. Run the trained CNN to classify glasses / no_glasses
    5. Draw bounding box + label on the live feed

Run:
    python webcam_predict.py
Press 'q' to quit.
"""

import argparse
import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = (128, 128)
LABELS = {0: "Not Wearing Glasses", 1: "Wearing Glasses"}


def preprocess_face(face_img):
    face_img = cv2.resize(face_img, IMG_SIZE)
    face_img = face_img.astype("float32") / 255.0
    face_img = np.expand_dims(face_img, axis=0)
    return face_img


def main(model_path, camera_index, confidence_threshold):
    print("Loading model...")
    model = load_model(model_path)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try a different --camera index.")

    print("Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)  # mirror for a natural selfie view
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            face_roi = frame[y:y + h, x:x + w]
            if face_roi.size == 0:
                continue

            processed = preprocess_face(face_roi)
            pred = model.predict(processed, verbose=0)[0][0]

            label_idx = int(pred > 0.5)
            label = LABELS[label_idx]
            confidence = pred if label_idx == 1 else 1 - pred

            color = (0, 200, 0) if label_idx == 1 else (0, 0, 220)
            text = f"{label} ({confidence * 100:.1f}%)"

            if confidence >= confidence_threshold:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                )

        cv2.imshow("Glasses Detection System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="glasses_model.h5")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf_threshold", type=float, default=0.6)
    args = parser.parse_args()
    main(args.model, args.camera, args.conf_threshold)

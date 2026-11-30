import cv2
import numpy as np
from pathlib import Path

# Project folder
project_path = Path(__file__).resolve().parent

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(str(project_path / "face_model.yml"))

# Load person names
with open(
    project_path / "label_names.txt",
    "r",
    encoding="utf-8"
) as file:
    names = file.read().splitlines()

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not opening!")
    exit()

print("Face Recognition Started!")
print("Press Q to quit.")

while True:
    ret, frame = camera.read()

    if not ret:
        print("Cannot read camera!")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    detected_faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in detected_faces:

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)

        if label < len(names) and confidence < 70:
            person_name = names[label]
            display_text = person_name
        else:
            display_text = "Unknown"

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            display_text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Face Recognition System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
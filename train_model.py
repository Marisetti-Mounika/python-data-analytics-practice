import cv2
import numpy as np
from pathlib import Path

# Project folder location
project_path = Path(__file__).resolve().parent
dataset_path = project_path / "dataset"

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Face recognition model
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
names = []

# Read person folders
person_folders = sorted(
    folder for folder in dataset_path.iterdir()
    if folder.is_dir()
)

for label, person_folder in enumerate(person_folders):

    person_name = person_folder.name
    names.append(person_name)

    print("Reading images:", person_name)

    for image_path in person_folder.iterdir():

        # Read image
        image = cv2.imread(str(image_path))

        if image is None:
            print("Cannot read image:", image_path.name)
            continue

        # Convert image to grayscale
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Detect faces
        detected_faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(30, 30)
        )

        if len(detected_faces) == 0:
            print("Face not found:", image_path.name)
            continue

        # Select the largest face
        x, y, w, h = max(
            detected_faces,
            key=lambda face: face[2] * face[3]
        )

        # Crop face
        face = gray[y:y+h, x:x+w]

        # Resize face
        face = cv2.resize(face, (200, 200))

        # Store face and label
        faces.append(face)
        labels.append(label)

# Train the model
if len(faces) == 0:

    print("No faces found in dataset!")
    print("Please check your photos.")

else:

    labels = np.array(
        labels,
        dtype=np.int32
    )

    recognizer.train(faces, labels)

    # Save trained model
    recognizer.save(
        str(project_path / "face_model.yml")
    )

    # Save person names
    with open(
        project_path / "label_names.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(names))

    print("Model training completed!")
    print("Total face images:", len(faces))
    print("People:", names)
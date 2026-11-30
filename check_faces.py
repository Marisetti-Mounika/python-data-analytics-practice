import cv2
from pathlib import Path

project_path = Path(__file__).resolve().parent
dataset_path = project_path / "dataset"

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

detector = cv2.CascadeClassifier(cascade_path)

print("Face detector loaded:", not detector.empty())

image_extensions = [
    ".jpg", ".jpeg", ".png", ".bmp"
]

total_images = 0
total_faces = 0

for image_path in (dataset_path / "mounika").rglob("*"):

    if image_path.suffix.lower() not in image_extensions:
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print("Image cannot be opened:", image_path.name)
        continue

    total_images += 1

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Resize very large images for easier detection
    height, width = gray.shape

    if width > 1000:
        new_height = int(height * 1000 / width)
        gray = cv2.resize(gray, (1000, new_height))

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(20, 20)
    )

    print(image_path.name, "Faces:", len(faces))

    total_faces += len(faces)

print("\nTotal images opened:", total_images)
print("Total faces detected:", total_faces)
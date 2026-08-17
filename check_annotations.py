import cv2
import os
import random

IMAGE_DIR = "train/images"
LABEL_DIR = "train/labels"

CLASS_NAMES = {
    0: "Motorcycle",
    1: "With-helmet",
    2: "Without-helmet"
}

image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

random.seed(42)
selected = random.sample(image_files, min(10, len(image_files)))

for image_file in selected:

    image_path = os.path.join(IMAGE_DIR, image_file)
    label_path = os.path.join(
        LABEL_DIR,
        os.path.splitext(image_file)[0] + ".txt"
    )

    image = cv2.imread(image_path)

    if image is None:
        continue

    h, w = image.shape[:2]

    if os.path.exists(label_path):

        with open(label_path, "r") as f:
            lines = f.readlines()

        for line in lines:

            data = line.strip().split()

            if len(data) != 5:
                continue

            class_id = int(data[0])
            x_center = float(data[1])
            y_center = float(data[2])
            box_width = float(data[3])
            box_height = float(data[4])

            x1 = int((x_center - box_width / 2) * w)
            y1 = int((y_center - box_height / 2) * h)
            x2 = int((x_center + box_width / 2) * w)
            y2 = int((y_center + box_height / 2) * h)

            label = CLASS_NAMES.get(class_id, "Unknown")

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("Annotation Check", image)

    key = cv2.waitKey(0)

    if key == 27:
        break

cv2.destroyAllWindows()
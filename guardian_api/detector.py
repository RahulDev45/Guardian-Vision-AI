from pathlib import Path

from ultralytics import YOLO


MODEL_PATH = Path(
    "runs/detect/guardian_vision/baseline3/weights/best.pt"
)

IMAGE_SIZE = 512
CONFIDENCE = 0.25


class GuardianDetector:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        print("Loading Guardian Vision model...")
        self.model = YOLO(str(MODEL_PATH))
        print("Guardian Vision model loaded successfully.")

    def predict(self, image_path):

        results = self.model.predict(
            source=image_path,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            verbose=False
        )

        result = results[0]

        detections = []

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = result.names[class_id]

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            })

        return detections
from ultralytics import YOLO


def main():
    # Load lightweight pretrained YOLO model
    model = YOLO("yolo11n.pt")

    # Train the model
    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        project="guardian_vision",
        name="baseline"
    )


if __name__ == "__main__":
    main()
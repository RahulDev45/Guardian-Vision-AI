from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException

from guardian_api.detector import GuardianDetector
from guardian_api.analyzer import analyze_compliance


app = FastAPI(
    title="Guardian Vision AI API",
    description="Computer vision API for motorcycle helmet compliance detection",
    version="1.0.0"
)


detector = GuardianDetector()


@app.get("/")
def root():
    return {
        "project": "Guardian Vision AI",
        "status": "running",
        "service": "helmet compliance detection"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "Guardian Vision YOLO"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/jpg"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are supported."
        )

    upload_dir = Path("week4_results/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = upload_dir / file.filename

    contents = await file.read()

    with open(file_path, "wb") as output:
        output.write(contents)

    try:
        detections = detector.predict(str(file_path))

        compliance = analyze_compliance(detections)

        return {
            "image": file.filename,
            "helmet_status": compliance["helmet_status"],
            "risk_status": compliance["risk_status"],
            "detection_count": len(detections),
            "detections": detections
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
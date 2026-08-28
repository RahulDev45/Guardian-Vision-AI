from typing import List
from pydantic import BaseModel


class Detection(BaseModel):
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class PredictionResponse(BaseModel):
    image: str
    helmet_status: str
    risk_status: str
    detection_count: int
    detections: List[Detection]
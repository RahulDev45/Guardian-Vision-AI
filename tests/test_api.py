from pathlib import Path

from fastapi.testclient import TestClient

from guardian_api.app import app


client = TestClient(app)


TEST_IMAGE = Path("guardian_test/test1.jpg.png")


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "Guardian Vision AI"
    assert data["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model"] == "Guardian Vision YOLO"


def test_predict_with_valid_image():
    assert TEST_IMAGE.exists()

    with open(TEST_IMAGE, "rb") as image:
        response = client.post(
            "/predict",
            files={
                "file": (
                    TEST_IMAGE.name,
                    image,
                    "image/png"
                )
            }
        )

    assert response.status_code == 200

    data = response.json()

    assert "image" in data
    assert "helmet_status" in data
    assert "risk_status" in data
    assert "detection_count" in data
    assert "detections" in data

    assert isinstance(data["detection_count"], int)
    assert isinstance(data["detections"], list)


def test_predict_rejects_invalid_file_type():
    response = client.post(
        "/predict",
        files={
            "file": (
                "test.txt",
                b"This is not an image.",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400

    data = response.json()

    assert "Only JPG and PNG images are supported." in data["detail"]
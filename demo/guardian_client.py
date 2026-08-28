import requests
from pathlib import Path


API_URL = "http://127.0.0.1:8000/predict"


def analyze_image(image_path):
    path = Path(image_path)

    if not path.exists():
        print(f"Image not found: {path}")
        return

    print("\n" + "=" * 60)
    print("GUARDIAN VISION AI - CLIENT APPLICATION")
    print("=" * 60)

    print(f"Sending image: {path.name}")

    try:
        with open(path, "rb") as image_file:

            response = requests.post(
                API_URL,
                files={
                    "file": (
                        path.name,
                        image_file,
                        "image/png"
                    )
                },
                timeout=120
            )

        if response.status_code != 200:
            print(f"API request failed: HTTP {response.status_code}")
            print(response.text)
            return

        result = response.json()

        print("\n--- ANALYSIS RESULT ---")
        print(f"Image: {result['image']}")
        print(f"Helmet Status: {result['helmet_status']}")
        print(f"Risk Status: {result['risk_status']}")
        print(f"Detections: {result['detection_count']}")

        print("\n--- DETECTIONS ---")

        for detection in result["detections"]:
            print(
                f"{detection['class_name']} | "
                f"Confidence: {detection['confidence']:.3f}"
            )

        print("\nIntegration successful.")

    except requests.exceptions.ConnectionError:
        print(
            "Could not connect to Guardian Vision API. "
            "Make sure the FastAPI server is running."
        )

    except requests.exceptions.Timeout:
        print("API request timed out.")

    except Exception as error:
        print(f"Unexpected error: {error}")


if __name__ == "__main__":

    test_image = "guardian_test/test1.jpg.png"

    analyze_image(test_image)
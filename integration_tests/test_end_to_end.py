import requests
import csv
from pathlib import Path


API_URL = "http://127.0.0.1:8000/predict"

TEST_IMAGES = [
    "guardian_test/test1.jpg.png",
    "guardian_test/test2.jpg.png",
    "guardian_test/test3.jpg.png",
    "guardian_test/test4.jpg.png",
]


def test_image(image_path):
    print("\n" + "=" * 60)
    print(f"Testing: {image_path}")
    print("=" * 60)

    path = Path(image_path)

    if not path.exists():
        print("ERROR: Image not found.")

        return {
            "image": image_path,
            "status_code": "FILE_NOT_FOUND",
            "helmet_status": "",
            "risk_status": "",
            "detection_count": ""
        }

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

        print(f"HTTP Status: {response.status_code}")

        if response.status_code != 200:
            print("API ERROR:")
            print(response.text)

            return {
                "image": path.name,
                "status_code": response.status_code,
                "helmet_status": "ERROR",
                "risk_status": "ERROR",
                "detection_count": ""
            }

        data = response.json()

        print(f"Helmet Status: {data['helmet_status']}")
        print(f"Risk Status: {data['risk_status']}")
        print(f"Detection Count: {data['detection_count']}")

        for detection in data["detections"]:
            print(
                f"  - {detection['class_name']} "
                f"({detection['confidence']:.3f})"
            )

        return {
            "image": path.name,
            "status_code": response.status_code,
            "helmet_status": data["helmet_status"],
            "risk_status": data["risk_status"],
            "detection_count": data["detection_count"]
        }

    except requests.exceptions.ConnectionError:

        print(
            "ERROR: Could not connect to Guardian Vision API."
        )

        print(
            "Make sure the FastAPI server is running."
        )

        return {
            "image": path.name,
            "status_code": "CONNECTION_ERROR",
            "helmet_status": "ERROR",
            "risk_status": "ERROR",
            "detection_count": ""
        }

    except requests.exceptions.Timeout:

        print("ERROR: API request timed out.")

        return {
            "image": path.name,
            "status_code": "TIMEOUT",
            "helmet_status": "ERROR",
            "risk_status": "ERROR",
            "detection_count": ""
        }

    except Exception as error:

        print(f"ERROR: {error}")

        return {
            "image": path.name,
            "status_code": "ERROR",
            "helmet_status": "ERROR",
            "risk_status": "ERROR",
            "detection_count": ""
        }


def main():

    results = []

    print("\n" + "=" * 60)
    print("GUARDIAN VISION AI - END-TO-END INTEGRATION TEST")
    print("=" * 60)

    for image in TEST_IMAGES:
        result = test_image(image)
        results.append(result)

    output_dir = Path("week4_results")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "end_to_end_test_results.csv"

    with open(output_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "status_code",
                "helmet_status",
                "risk_status",
                "detection_count"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("END-TO-END TEST SUMMARY")
    print("=" * 60)

    successful_requests = 0

    for result in results:

        if result["status_code"] == 200:
            successful_requests += 1

        print(
            f"{result['image']:25} | "
            f"HTTP {result['status_code']} | "
            f"{result['helmet_status']:15} | "
            f"{result['risk_status']}"
        )

    print("\n" + "-" * 60)
    print(
        f"Successful API requests: "
        f"{successful_requests}/{len(results)}"
    )

    print("\nResults saved to:")
    print(output_file)


if __name__ == "__main__":
    main()
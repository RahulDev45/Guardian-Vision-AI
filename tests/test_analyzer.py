from guardian_api.analyzer import analyze_compliance


def test_compliant_detection():
    detections = [
        {
            "class_name": "With-helmet",
            "confidence": 0.90,
            "x1": 100,
            "y1": 100,
            "x2": 200,
            "y2": 200
        }
    ]

    result = analyze_compliance(detections)

    assert result["helmet_status"] == "COMPLIANT"
    assert result["risk_status"] == "LOW"


def test_non_compliant_detection():
    detections = [
        {
            "class_name": "Without-helmet",
            "confidence": 0.90,
            "x1": 100,
            "y1": 100,
            "x2": 200,
            "y2": 200
        }
    ]

    result = analyze_compliance(detections)

    assert result["helmet_status"] == "NON_COMPLIANT"
    assert result["risk_status"] == "HIGH"


def test_no_helmet_data():
    detections = [
        {
            "class_name": "Motorcycle",
            "confidence": 0.80,
            "x1": 100,
            "y1": 100,
            "x2": 300,
            "y2": 300
        }
    ]

    result = analyze_compliance(detections)

    assert result["helmet_status"] == "NO_HELMET_DATA"
    assert result["risk_status"] == "UNKNOWN"


def test_empty_detections():
    detections = []

    result = analyze_compliance(detections)

    assert result["helmet_status"] == "NO_HELMET_DATA"
    assert result["risk_status"] == "UNKNOWN"


def test_non_compliant_overrides_compliant():
    detections = [
        {
            "class_name": "With-helmet",
            "confidence": 0.90,
            "x1": 100,
            "y1": 100,
            "x2": 200,
            "y2": 200
        },
        {
            "class_name": "Without-helmet",
            "confidence": 0.85,
            "x1": 200,
            "y1": 100,
            "x2": 300,
            "y2": 200
        }
    ]

    result = analyze_compliance(detections)

    assert result["helmet_status"] == "NON_COMPLIANT"
    assert result["risk_status"] == "HIGH"
def analyze_compliance(detections):
    """
    Convert YOLO helmet detections into an application-level
    compliance and risk decision.
    """

    helmet_count = 0
    without_helmet_count = 0

    for detection in detections:
        class_name = detection["class_name"].lower()

        if class_name == "with-helmet":
            helmet_count += 1

        elif class_name == "without-helmet":
            without_helmet_count += 1

    if without_helmet_count > 0:
        helmet_status = "NON_COMPLIANT"
        risk_status = "HIGH"

    elif helmet_count > 0:
        helmet_status = "COMPLIANT"
        risk_status = "LOW"

    else:
        helmet_status = "NO_HELMET_DATA"
        risk_status = "UNKNOWN"

    return {
        "helmet_status": helmet_status,
        "risk_status": risk_status
    }
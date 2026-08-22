from ultralytics import YOLO
import torch
import time
import csv
import os

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "runs/detect/guardian_vision/baseline3/weights/best.pt"

IMAGES = [
    "guardian_test/test1.jpg.png",
    "guardian_test/test2.jpg.png",
    "guardian_test/test3.jpg.png",
    "guardian_test/test4.jpg.png",
]

CONF = 0.25

WARMUP_RUNS = 5
BENCHMARK_RUNS = 20

DEVICE = 0


# ==========================================
# BENCHMARK FUNCTION
# ==========================================

def benchmark(model, image_size, use_fp16):

    precision = "FP16" if use_fp16 else "FP32"

    print("\n" + "=" * 60)
    print(f"Testing {precision} @ {image_size}x{image_size}")
    print("=" * 60)

    # --------------------------------------
    # Warm-up
    # --------------------------------------

    print("Warm-up...")

    for image in IMAGES:

        for _ in range(WARMUP_RUNS):

            model.predict(
                source=image,
                imgsz=image_size,
                conf=CONF,
                device=DEVICE,
                half=use_fp16,
                verbose=False
            )

    torch.cuda.synchronize()

    # --------------------------------------
    # Benchmark
    # --------------------------------------

    times = []

    print("Benchmarking...")

    for image in IMAGES:

        for _ in range(BENCHMARK_RUNS):

            torch.cuda.synchronize()

            start = time.perf_counter()

            model.predict(
                source=image,
                imgsz=image_size,
                conf=CONF,
                device=DEVICE,
                half=use_fp16,
                verbose=False
            )

            torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(end - start)

    # --------------------------------------
    # Statistics
    # --------------------------------------

    average_time = sum(times) / len(times)

    fps = 1 / average_time

    minimum = min(times)

    maximum = max(times)

    print(f"Images tested: {len(IMAGES)}")
    print(f"Total measurements: {len(times)}")
    print(f"Average: {average_time * 1000:.2f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"Minimum: {minimum * 1000:.2f} ms")
    print(f"Maximum: {maximum * 1000:.2f} ms")

    return {
        "Configuration": f"{precision} {image_size}",
        "Image Size": image_size,
        "Precision": precision,
        "Images": len(IMAGES),
        "Measurements": len(times),
        "Average Inference Time (ms)": round(
            average_time * 1000, 2
        ),
        "FPS": round(fps, 2),
        "Minimum Time (ms)": round(
            minimum * 1000, 2
        ),
        "Maximum Time (ms)": round(
            maximum * 1000, 2
        )
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("Loading Guardian Vision model...")

    model = YOLO(MODEL_PATH)

    print("Model loaded successfully.")

    results = []

    # FP32 640
    results.append(
        benchmark(
            model,
            640,
            False
        )
    )

    # FP16 640
    results.append(
        benchmark(
            model,
            640,
            True
        )
    )

    # FP32 512
    results.append(
        benchmark(
            model,
            512,
            False
        )
    )

    # FP16 512
    results.append(
        benchmark(
            model,
            512,
            True
        )
    )

    # ======================================
    # SAVE RESULTS
    # ======================================

    os.makedirs("benchmarks", exist_ok=True)

    output_file = (
        "benchmarks/"
        "final_multi_image_benchmark.csv"
    )

    fieldnames = [
        "Configuration",
        "Image Size",
        "Precision",
        "Images",
        "Measurements",
        "Average Inference Time (ms)",
        "FPS",
        "Minimum Time (ms)",
        "Maximum Time (ms)"
    ]

    with open(
        output_file,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    # ======================================
    # FINAL TABLE
    # ======================================

    print("\n")
    print("=" * 75)
    print("FINAL MULTI-IMAGE BENCHMARK")
    print("=" * 75)

    for result in results:

        print(
            f"{result['Configuration']:10} | "
            f"{result['Average Inference Time (ms)']:8.2f} ms | "
            f"{result['FPS']:5.2f} FPS"
        )

    print("=" * 75)

    print(
        f"\nSaved to:\n{output_file}"
    )


# ==========================================
# WINDOWS ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
from ultralytics import YOLO
import torch
import time
import csv
import os

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "runs/detect/guardian_vision/baseline3/weights/best.pt"

# Use ONE image for every benchmark
SOURCE_IMAGE = "guardian_test/test1.jpg.png"

CONF = 0.25

WARMUP_RUNS = 10
BENCHMARK_RUNS = 50

DEVICE = 0


# ==========================================
# BENCHMARK FUNCTION
# ==========================================

def benchmark(model, image_size, use_fp16):

    print("\n" + "=" * 50)
    print(
        f"Testing: "
        f"{'FP16' if use_fp16 else 'FP32'} "
        f"{image_size}x{image_size}"
    )
    print("=" * 50)

    # -----------------------------
    # Warm-up
    # -----------------------------

    print("Warming up GPU...")

    for _ in range(WARMUP_RUNS):

        model.predict(
            source=SOURCE_IMAGE,
            imgsz=image_size,
            conf=CONF,
            device=DEVICE,
            half=use_fp16,
            verbose=False
        )

    # Make sure GPU work is finished
    torch.cuda.synchronize()

    print("Starting benchmark...")

    times = []

    # -----------------------------
    # Benchmark
    # -----------------------------

    for i in range(BENCHMARK_RUNS):

        torch.cuda.synchronize()

        start = time.perf_counter()

        model.predict(
            source=SOURCE_IMAGE,
            imgsz=image_size,
            conf=CONF,
            device=DEVICE,
            half=use_fp16,
            verbose=False
        )

        torch.cuda.synchronize()

        end = time.perf_counter()

        elapsed = end - start

        times.append(elapsed)

    # -----------------------------
    # Statistics
    # -----------------------------

    average_time = sum(times) / len(times)

    fps = 1 / average_time

    min_time = min(times)

    max_time = max(times)

    print(
        f"Average: {average_time * 1000:.2f} ms"
    )

    print(
        f"FPS: {fps:.2f}"
    )

    print(
        f"Minimum: {min_time * 1000:.2f} ms"
    )

    print(
        f"Maximum: {max_time * 1000:.2f} ms"
    )

    return {
        "Image Size": image_size,
        "Precision": "FP16" if use_fp16 else "FP32",
        "Average Inference Time (ms)": round(
            average_time * 1000, 2
        ),
        "FPS": round(fps, 2),
        "Minimum Time (ms)": round(
            min_time * 1000, 2
        ),
        "Maximum Time (ms)": round(
            max_time * 1000, 2
        )
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("Loading Guardian Vision model...")

    model = YOLO(MODEL_PATH)

    print("Model loaded successfully.")

    # ======================================
    # RUN ALL FOUR CONFIGURATIONS
    # ======================================

    results = []

    # 1. FP32 640
    result = benchmark(
        model,
        image_size=640,
        use_fp16=False
    )

    result["Configuration"] = "FP32 640"

    results.append(result)

    # 2. FP16 640
    result = benchmark(
        model,
        image_size=640,
        use_fp16=True
    )

    result["Configuration"] = "FP16 640"

    results.append(result)

    # 3. FP32 512
    result = benchmark(
        model,
        image_size=512,
        use_fp16=False
    )

    result["Configuration"] = "FP32 512"

    results.append(result)

    # 4. FP16 512
    result = benchmark(
        model,
        image_size=512,
        use_fp16=True
    )

    result["Configuration"] = "FP16 512"

    results.append(result)

    # ======================================
    # SAVE RESULTS
    # ======================================

    os.makedirs("benchmarks", exist_ok=True)

    output_file = (
        "benchmarks/"
        "final_benchmark_results.csv"
    )

    fieldnames = [
        "Configuration",
        "Image Size",
        "Precision",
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
    # DISPLAY FINAL TABLE
    # ======================================

    print("\n")
    print("=" * 70)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 70)

    for result in results:

        print(
            f"{result['Configuration']:10} | "
            f"{result['Average Inference Time (ms)']:8.2f} ms | "
            f"{result['FPS']:5.2f} FPS"
        )

    print("=" * 70)

    print(
        f"\nResults saved to:\n"
        f"{output_file}"
    )


# ==========================================
# WINDOWS ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
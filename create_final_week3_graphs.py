import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = "benchmarks/final_multi_image_benchmark.csv"

OUTPUT_DIR = "benchmarks/week3_final"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# LOAD BENCHMARK DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("\n========== FINAL WEEK 3 BENCHMARK ==========\n")
print(df.to_string(index=False))


# ==========================================
# 1. FPS COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    df["Configuration"],
    df["FPS"]
)

plt.xlabel("Configuration")
plt.ylabel("FPS")
plt.title("Guardian Vision - FPS Comparison")

plt.xticks(rotation=20)

for i, value in enumerate(df["FPS"]):
    plt.text(
        i,
        value + 0.05,
        f"{value:.2f}",
        ha="center"
    )

plt.tight_layout()

fps_path = os.path.join(
    OUTPUT_DIR,
    "week3_fps_comparison.png"
)

plt.savefig(
    fps_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 2. INFERENCE TIME COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    df["Configuration"],
    df["Average Inference Time (ms)"]
)

plt.xlabel("Configuration")
plt.ylabel("Average Inference Time (ms)")
plt.title(
    "Guardian Vision - Inference Time Comparison"
)

plt.xticks(rotation=20)

for i, value in enumerate(
    df["Average Inference Time (ms)"]
):
    plt.text(
        i,
        value + 0.5,
        f"{value:.2f}",
        ha="center"
    )

plt.tight_layout()

time_path = os.path.join(
    OUTPUT_DIR,
    "week3_inference_time_comparison.png"
)

plt.savefig(
    time_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 3. ACCURACY COMPARISON
# ==========================================

accuracy_data = pd.DataFrame({
    "Configuration": [
        "Baseline\n640 FP32",
        "Optimized\n512 FP32"
    ],
    "mAP50": [
        0.7978172469538934,
        0.8014744245429309
    ],
    "mAP50-95": [
        0.5121265326167878,
        0.5128624916639085
    ]
})

plt.figure(figsize=(9, 6))

x = range(len(accuracy_data))

width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    accuracy_data["mAP50"],
    width=width,
    label="mAP@50"
)

plt.bar(
    [i + width / 2 for i in x],
    accuracy_data["mAP50-95"],
    width=width,
    label="mAP@50-95"
)

plt.xlabel("Configuration")
plt.ylabel("mAP")
plt.title("Guardian Vision - Accuracy Comparison")

plt.xticks(
    list(x),
    accuracy_data["Configuration"]
)

plt.legend()

plt.tight_layout()

accuracy_path = os.path.join(
    OUTPUT_DIR,
    "week3_accuracy_comparison.png"
)

plt.savefig(
    accuracy_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 4. CREATE FINAL SUMMARY CSV
# ==========================================

baseline_fps = df.iloc[0]["FPS"]
optimized_fps = df.iloc[2]["FPS"]

baseline_time = df.iloc[0][
    "Average Inference Time (ms)"
]

optimized_time = df.iloc[2][
    "Average Inference Time (ms)"
]

fps_improvement = (
    (optimized_fps - baseline_fps)
    / baseline_fps
) * 100

time_reduction = (
    (baseline_time - optimized_time)
    / baseline_time
) * 100

summary = pd.DataFrame({
    "Metric": [
        "Baseline FPS",
        "Optimized FPS",
        "FPS Improvement (%)",
        "Baseline Inference Time (ms)",
        "Optimized Inference Time (ms)",
        "Inference Time Reduction (%)",
        "Baseline mAP50",
        "Optimized mAP50",
        "Baseline mAP50-95",
        "Optimized mAP50-95"
    ],
    "Value": [
        round(baseline_fps, 2),
        round(optimized_fps, 2),
        round(fps_improvement, 2),
        round(baseline_time, 2),
        round(optimized_time, 2),
        round(time_reduction, 2),
        0.7978,
        0.8015,
        0.5121,
        0.5129
    ]
})

summary_path = os.path.join(
    OUTPUT_DIR,
    "week3_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\n==========================================")
print("WEEK 3 GRAPH GENERATION COMPLETE")
print("==========================================")

print(f"\nFPS graph:")
print(fps_path)

print(f"\nInference-time graph:")
print(time_path)

print(f"\nAccuracy graph:")
print(accuracy_path)

print(f"\nSummary:")
print(summary_path)

print("\n==========================================")
print(
    f"FPS improvement: "
    f"{fps_improvement:.2f}%"
)

print(
    f"Inference-time reduction: "
    f"{time_reduction:.2f}%"
)

print("==========================================")
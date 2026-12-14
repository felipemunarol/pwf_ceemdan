import numpy as np
import matplotlib.pyplot as plt
import glob
import os

# ============================================================
# Configuration
# ============================================================

CV = True
PREDICTIONS_DIR = "predictions"

OUTPUT_DIR = os.path.join(PREDICTIONS_DIR, "errors")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12
})

# ============================================================
# 1. Load reference data
# ============================================================

suffix = "_cv" if CV else ""

y_test_file = os.path.join(
    PREDICTIONS_DIR,
    f"y_test{suffix}.txt"
)

y_test = np.asarray(
    np.loadtxt(y_test_file)
).reshape(-1)

print(f"Reference samples: {len(y_test)}")

# ============================================================
# 2. Load model predictions
# ============================================================

pred_files = sorted(
    glob.glob(os.path.join(PREDICTIONS_DIR, "y_pred*.txt"))
)

predictions = {}

for file in pred_files:

    filename = os.path.basename(file)

    if CV and not filename.endswith("_cv.txt"):
        continue

    if not CV and filename.endswith("_cv.txt"):
        continue

    model_name = filename.replace("y_pred_", "")
    model_name = model_name.replace(".txt", "")

    y_pred = np.asarray(
        np.loadtxt(file)
    ).reshape(-1)

    if len(y_pred) != len(y_test):
        print(f"Skipping {model_name}: incompatible dimensions.")
        continue

    predictions[model_name] = y_pred

print(f"Models loaded: {len(predictions)}")

# ============================================================
# 3. Calculate residuals
# ============================================================

errors = {}

for model_name, y_pred in predictions.items():

    errors[model_name] = y_test - y_pred

# ============================================================
# 4. Individual error plots
# ============================================================

for model_name, error in errors.items():

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        error,
        linewidth=1.3
    )

    ax.axhline(
        0,
        color='black',
        linestyle='--',
        linewidth=1.5
    )

    ax.set_title(f'Forecast Error - {model_name}')
    ax.set_xlabel('Samples')
    ax.set_ylabel('Error (Power)')

    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_file = os.path.join(
        OUTPUT_DIR,
        f'{model_name}_error.pdf'
    )

    plt.savefig(output_file, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_file}")

# ============================================================
# 5. Comparative error plot
# ============================================================

fig, ax = plt.subplots(figsize=(16, 8))

for model_name, error in errors.items():

    ax.plot(
        error,
        linewidth=1.2,
        label=model_name
    )

ax.axhline(
    0,
    color='black',
    linestyle='--',
    linewidth=1.5
)

ax.set_title('Forecast Error Comparison')
ax.set_xlabel('Samples')
ax.set_ylabel('Error (Power)')

ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

output_file = os.path.join(
    OUTPUT_DIR,
    'all_models_errors.pdf'
)

plt.savefig(output_file, bbox_inches='tight')
plt.close()

print(f"Saved: {output_file}")

# ============================================================
# 6. Error distribution
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

for model_name, error in errors.items():

    ax.hist(
        error,
        bins=50,
        density=True,
        histtype='step',
        linewidth=1.8,
        label=model_name
    )

ax.axvline(
    0,
    color='black',
    linestyle='--',
    linewidth=1.5
)

ax.set_title('Forecast Error Distribution')
ax.set_xlabel('Error (Power)')
ax.set_ylabel('Probability Density')

ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

output_file = os.path.join(
    OUTPUT_DIR,
    'all_models_error_distribution.pdf'
)

plt.savefig(output_file, bbox_inches='tight')
plt.close()

print(f"Saved: {output_file}")

print("\nError analysis completed.")
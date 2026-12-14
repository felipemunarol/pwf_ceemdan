import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb, to_hex
import glob
import os

# ============================================================
# Configuration
# ============================================================

CV = True
PREDICTIONS_DIR = "predictions"

OUTPUT_DIR = os.path.join(PREDICTIONS_DIR, "residuals")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12
})


MODEL_NAMES = {
    'proposed_method': 'Baseline',
    'proposed_method_stable_and_dropout': 'Baseline modified',
    'proposed_method_without_ewt': 'Baseline without EWT',
    'lstm': 'LSTM',
    'gru': 'GRU',
    'bilstm': 'BiLSTM',
    'bigru': 'BiGRU',
    'svr': 'SVR',
    'mlp': 'MLP',
    'transformer': 'Transformer'
}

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
original_names = {}

for file in pred_files:

    filename = os.path.basename(file)

    if CV and not filename.endswith("_cv.txt"):
        continue

    if not CV and filename.endswith("_cv.txt"):
        continue

    model_name = filename.replace("y_pred_", "").replace(".txt", "")

    original_name = model_name

    display_name = model_name.replace("_cv", "")

    display_name = MODEL_NAMES.get(
        display_name.lower(),
        display_name.replace("_", " ").title()
    )

    y_pred = np.asarray(
        np.loadtxt(file)
    ).reshape(-1)

    if len(y_pred) != len(y_test):
        print(f"Skipping {model_name}: incompatible dimensions.")
        continue

    predictions[display_name] = y_pred
    original_names[display_name] = original_name

print(f"Models loaded: {len(predictions)}")

# ============================================================
# 3. Calculate residuals
# ============================================================

residuals = {}

for model_name, y_pred in predictions.items():

    residuals[model_name] = y_test - y_pred

# Assign unique colors to all models
n_models = len(residuals)

palette = (
    list(plt.get_cmap('tab10').colors) +
    list(plt.get_cmap('Set3').colors)
)

MODEL_COLORS = {
    name: palette[i % len(palette)]
    for i, name in enumerate(residuals.keys())
}

# ============================================================
# 4. Individual residual plots
# ============================================================

for model_name, residual in residuals.items():

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        residual,
        linewidth=1.3,
        color=MODEL_COLORS.get(model_name)
    )

    ax.axhline(
        0,
        color='black',
        linestyle='--',
        linewidth=1.5
    )

    ax.set_title(f'Forecast residual - {model_name}')
    ax.set_xlabel('Samples')
    ax.set_ylabel('residual (Power)')

    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_file = os.path.join(
        OUTPUT_DIR,
        f'{original_names[model_name]}_residual.pdf'
    )

    plt.savefig(output_file, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_file}")

# ============================================================
# 5. Comparative residual plot
# ============================================================

fig, ax = plt.subplots(figsize=(16, 8))

for model_name, residual in residuals.items():

    ax.plot(
        residual,
        linewidth=1.2,
        label=model_name,
        color=MODEL_COLORS.get(model_name)
    )

ax.axhline(
    0,
    color='black',
    linestyle='--',
    linewidth=1.5
)

ax.set_title('Forecast residual Comparison')
ax.set_xlabel('Samples')
ax.set_ylabel('residual (Power)')

ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

output_file = os.path.join(
    OUTPUT_DIR,
    'all_models_residuals.pdf'
)

plt.savefig(output_file, bbox_inches='tight')
plt.close()

print(f"Saved: {output_file}")

# ============================================================
# 6. residual distribution
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

for model_name, residual in residuals.items():

    ax.hist(
        residual,
        bins=50,
        density=True,
        histtype='step',
        linewidth=1.8,
        label=model_name,
        color=MODEL_COLORS.get(model_name)
    )

ax.axvline(
    0,
    color='black',
    linestyle='--',
    linewidth=1.5
)

ax.set_title('Forecast residual Distribution')
ax.set_xlabel('residual (Power)')
ax.set_ylabel('Probability Density')

ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

output_file = os.path.join(
    OUTPUT_DIR,
    'all_models_residuals_distribution.pdf'
)

plt.savefig(output_file, bbox_inches='tight')
plt.close()

print(f"Saved: {output_file}")

print("\nresidual analysis completed.")
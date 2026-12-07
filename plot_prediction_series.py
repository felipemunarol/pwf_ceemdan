import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12
})

cv = True

dir = "predictions"
os.makedirs(dir, exist_ok=True)

# =========================
# 1. Load data
# =========================

if cv:
    dates = np.loadtxt(
        os.path.join(dir, 'dates_cv.txt'), dtype=str
    )
    y_test = np.loadtxt(
        os.path.join(dir, 'y_test_cv.txt')
    )
else:
    dates = np.loadtxt(
        os.path.join(dir, 'dates.txt'), dtype=str
    )
    y_test = np.loadtxt(
        os.path.join(dir, 'y_test.txt')
    )

dates = np.asarray(dates).reshape(-1)
dates = pd.to_datetime(dates, errors='coerce')

# =========================
# 2. Load ALL predictions
# =========================

pred_files = sorted(glob.glob(
    os.path.join(dir, "y_pred*.txt")
))

predictions = {}

for file in sorted(pred_files):
    filename = os.path.basename(file)

    if cv:
        if not filename.endswith("_cv.txt"):
            continue
    else:
        if filename.endswith("_cv.txt"):
            continue

    name = os.path.splitext(filename)[0]
    predictions[name] = np.loadtxt(file)

# =========================
# 3. Plot individual models
# =========================

for name, y_pred in predictions.items():

    try:

        plt.figure(figsize=(12, 6))

        plt.plot(
            y_test,
            label='Real',
            linewidth=2,
            color='black'
        )

        plt.plot(
            y_pred,
            linestyle='--',
            label=name
        )

        erro = y_test - y_pred

        q05 = np.percentile(erro, 5)
        q95 = np.percentile(erro, 95)

        lower = y_pred + q05
        upper = y_pred + q95

        plt.fill_between(
            np.arange(len(y_pred)),
            lower,
            upper,
            alpha=0.6,
            label='90% prediction interval'
        )

        plt.title('Wind Power Forecast')
        plt.xlabel('Samples')
        plt.ylabel('Power')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()

        output_file = os.path.join(
            dir,
            f"{name}.pdf"
        )

        plt.savefig(
            output_file,
            format='pdf',
            bbox_inches='tight'
        )

        plt.close()

        print(f"Gráfico salvo em: {output_file}")

    except Exception as e:
        print("Erro no plot do método {}".format(name))
        print(e)

# =========================
# 4. Plot all models together
# =========================

plt.figure(figsize=(16, 8))

plt.plot(
    y_test,
    label='Real',
    linewidth=2.5,
    color='black'
)

for name, y_pred in predictions.items():

    if len(y_pred) != len(y_test):
        print(
            f"Aviso: {name} possui {len(y_pred)} amostras, "
            f"enquanto y_test possui {len(y_test)}. Ignorando."
        )
        continue

    plt.plot(
        y_pred,
        linestyle='--',
        linewidth=1.5,
        label=name
    )

plt.title('Wind Power Forecast - Model Comparison')
plt.xlabel('Samples')
plt.ylabel('Power')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

output_file = os.path.join(
    dir,
    'all_models_comparison.pdf'
)

plt.savefig(
    output_file,
    format='pdf',
    bbox_inches='tight'
)

plt.close()

print(f"Gráfico comparativo salvo em: {output_file}")
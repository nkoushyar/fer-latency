import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from dataset import CLASSES

MODELS = ["small_cnn", "resnet18"]
LABELS = {"small_cnn": "Small CNN (0.39M)", "resnet18": "ResNet18 (11.2M)"}
COLORS = {"small_cnn": "tab:blue", "resnet18": "tab:orange"}

MAC = [
    ("cpu_batch1", "MacBook CPU, batch 1", "o"),
    ("mps_batch1", "MacBook MPS, batch 1", "s"),
    ("cpu_batch64", "MacBook CPU, batch 64", "^"),
    ("mps_batch64", "MacBook MPS, batch 64", "D"),
]
T4 = [
    ("cuda_batch1", "Colab T4 GPU, batch 1", "P"),
    ("cuda_batch64", "Colab T4 GPU, batch 64", "X"),
]

res = {m: json.load(open("results/{}_48.json".format(m))) for m in MODELS}
mac = json.load(open("results/latency_macbook.json"))
try:
    t4 = json.load(open("results/latency_colab_t4.json"))
except FileNotFoundError:
    t4 = None
    print("no Colab file found, plotting MacBook only")

settings = [(mac, MAC)]
if t4:
    settings.append((t4, T4))

# accuracy vs latency: every model/device/batch combination in one panel
fig, ax = plt.subplots(figsize=(8, 5))
for m in MODELS:
    y = res[m]["test_acc_clean"] * 100
    for data, rows in settings:
        for key, name, marker in rows:
            x = data["models"][m]["latency"][key]["per_image_ms"]
            ax.scatter(x, y, marker=marker, s=90, color=COLORS[m])

handles = []
for data, rows in settings:
    for key, name, marker in rows:
        handles.append(Line2D([], [], marker=marker, color="gray",
                              linestyle="", label=name))
for m in MODELS:
    handles.append(Line2D([], [], marker="o", color=COLORS[m],
                          linestyle="", label=LABELS[m]))
ax.legend(handles=handles, loc="upper center", ncol=2, fontsize=8)

ax.set_xscale("log")
ax.set_xlim(0.02, 5)
ax.set_xticks([0.03, 0.1, 0.3, 1, 3])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:g}".format(v)))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(57, 63.5)
ax.set_xlabel("latency per image (ms, log scale)")
ax.set_ylabel("clean test accuracy (%)")
ax.set_title("Accuracy vs. inference latency (MacBook + Colab T4, y-axis zoomed)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/accuracy_vs_latency.png", dpi=150)

# confusion matrices (row-normalized, full test set)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, m in zip(axes, MODELS):
    cm = np.array(res[m]["confusion_matrix"], dtype=float)
    cm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, "{:.2f}".format(cm[i, j]), ha="center",
                    va="center", fontsize=7)
    ax.set_title(LABELS[m])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=150)
print("saved results/accuracy_vs_latency.png and results/confusion_matrices.png")

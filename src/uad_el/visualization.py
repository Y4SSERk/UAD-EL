"""Small plotting helpers shared by the notebooks."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def show_images(images, titles=None, ncols: int = 6, size: float = 2.2):
    """Display grayscale images in a grid."""
    images = list(images)
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, image) in enumerate(zip(axes.flat, images)):
        ax.imshow(image, cmap="gray")
        if titles is not None:
            ax.set_title(titles[i], fontsize=8)
    fig.tight_layout()
    return fig


def plot_roc_pr(curves: dict, figsize=(10, 4)):
    """ROC and precision-recall curves. ``curves`` maps a name to (labels, scores)."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=figsize)
    for name, (labels, scores) in curves.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        ax_roc.plot(fpr, tpr, label=name)
        ax_pr.plot(recall, precision, label=name)
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    for ax in (ax_roc, ax_pr):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_score_distribution(labels, scores, threshold=None, ax=None, title="Anomaly score distribution"):
    """Overlaid histograms of the scores of healthy and defective images."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.linspace(np.min(scores), np.max(scores), 60)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.6, density=True, label="healthy")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.6, density=True, label="defective")
    if threshold is not None:
        ax.axvline(threshold, color="k", ls="--", lw=1, label="threshold")
    ax.set(xlabel="Anomaly score (higher = more anomalous)", ylabel="Density", title=title)
    ax.legend(fontsize=8)
    return ax

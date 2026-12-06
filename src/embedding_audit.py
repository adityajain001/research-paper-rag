"""Compare the geometry of document embeddings across benchmark corpora."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import create_embeddings, load_corpus


def measure(vectors):
    dimension_variance = vectors.var(axis=0, ddof=1)
    eigenvalues = np.linalg.eigvalsh(np.cov(vectors, rowvar=False)).clip(min=0)[::-1]
    norms = np.linalg.norm(vectors, axis=1)
    unit = vectors / norms[:, None]
    n = len(vectors)
    return {
        "chunks": n,
        "dimensions": vectors.shape[1],
        "mean_dimension_variance": float(dimension_variance.mean()),
        "total_variance": float(dimension_variance.sum()),
        "mean_norm": float(norms.mean()),
        "mean_pairwise_cosine": float((np.dot(unit.sum(axis=0), unit.sum(axis=0)) - n) / (n * (n - 1))),
        "effective_dimensions": float(eigenvalues.sum() ** 2 / np.square(eigenvalues).sum()),
        "normalized_variance_spectrum": (eigenvalues / eigenvalues.sum()).tolist(),
    }


def plot(groups, reports, output):
    vectors = np.concatenate([group[0] for group in groups.values()])
    centered = vectors - vectors.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    projection = centered @ axes[:2].T
    share = np.square(singular[:2]) / np.square(singular).sum()

    figure, plots = plt.subplots(1, len(groups), figsize=(15, 5), sharex=True, sharey=True,
                                layout="constrained", squeeze=False)
    offset = 0
    for axis, (label, (points, papers)) in zip(plots[0], groups.items()):
        coords = projection[offset:offset + len(points)]
        offset += len(points)
        for paper, color in zip(sorted(set(papers)), plt.cm.tab10.colors):
            mask = papers == paper
            axis.scatter(*coords[mask].T, s=10, alpha=0.55, color=color, label=paper, linewidths=0)
        axis.set_title(f"{label} · {len(points):,} chunks")
        axis.set_xlabel(f"PC1 ({share[0]:.1%} of pooled variance)")
        axis.legend(loc="best", fontsize=8, markerscale=1.3)
        axis.grid(alpha=0.18)
    plots[0][0].set_ylabel(f"PC2 ({share[1]:.1%} of pooled variance)")
    figure.suptitle("Document chunk embeddings on shared PCA axes", fontsize=16)
    figure.savefig(output / "embedding-pca.png", dpi=170)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    for label, report in reports.items():
        spectrum = report["normalized_variance_spectrum"]
        axis.plot(np.arange(1, len(spectrum) + 1), np.cumsum(spectrum), linewidth=2, label=label)
    axis.set(xlabel="Number of principal components", ylabel="Fraction of variance explained",
             title="How quickly embedding variance concentrates")
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.2)
    axis.legend()
    figure.savefig(output / "embedding-variance.png", dpi=170)
    plt.close(figure)
    return share


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--robotics-transfer", type=Path)
    parser.add_argument("--language-models", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    groups = {}
    reports = {}
    folders = {
        "Original robotics": args.original,
        "Additional robotics": args.robotics_transfer,
        "Language models": args.language_models,
    }
    for label, folder in folders.items():
        if folder is None:
            continue
        chunks = sorted(load_corpus(folder), key=lambda chunk: chunk["paper"])
        if len(chunks) < 2:
            parser.error(f"Need at least two document chunks for {label}")
        vectors = create_embeddings(chunks, encoder).astype(np.float64)
        groups[label] = vectors, np.array([chunk["paper"] for chunk in chunks])
        reports[label] = measure(vectors)

    added = [vectors for label, (vectors, _) in groups.items() if label != "Original robotics"]
    if added:
        reports["New papers combined"] = measure(np.concatenate(added))
    args.output.mkdir(parents=True, exist_ok=True)
    share = plot(groups, reports, args.output)
    report = {"model": "all-MiniLM-L6-v2", "shared_pca_variance": share.tolist(), "groups": reports}
    (args.output / "embedding-report.json").write_text(json.dumps(report, indent=2) + "\n")
    for label, summary in reports.items():
        print(label, {key: value for key, value in summary.items() if key != "normalized_variance_spectrum"})


if __name__ == "__main__":
    main()

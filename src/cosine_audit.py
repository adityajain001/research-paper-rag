"""Compare actual retrieval scores with scores for the labeled evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from benchmark_cases import load_cases
from evaluate_starter import matches
from ingest import create_embeddings, load_corpus


def measure(cases, chunks, model, vectors):
    cases = [case for case in cases if not case.get("exclude")]
    scores = cosine_similarity(model.encode([case["question"] for case in cases]), vectors)
    results = []
    for case, row in zip(cases, scores):
        ranked = row.argsort()[::-1]
        facts = []
        for fact in case["facts"]:
            evidence = next((i for i, index in enumerate(ranked, 1) if matches(fact, chunks[index])), None)
            facts.append({
                "paper": fact["paper"],
                "rank": evidence,
                "score": float(row[ranked[evidence - 1]]) if evidence else None,
            })
        results.append({
            "id": case["id"], "question": case["question"],
            "top_3": row[ranked[:3]].tolist(), "facts": facts,
        })
    return results


def distribution(values):
    array = np.array(values)
    return {
        "n": len(values),
        "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1)),
        "sample_variance": float(array.var(ddof=1)),
        "median": float(np.median(array)),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
    }


def summarize(rows):
    facts = [(fact, row["top_3"][-1]) for row in rows for fact in row["facts"]]
    labeled = [(fact, cutoff) for fact, cutoff in facts if fact["score"] is not None]
    return {
        "questions": len(rows),
        "facts_without_matching_anchor": len(facts) - len(labeled),
        "top_1": distribution([row["top_3"][0] for row in rows]),
        "rank_3": distribution([row["top_3"][-1] for row in rows]),
        "evidence": distribution([fact["score"] for fact, _ in labeled]),
        "evidence_minus_rank_3": distribution([fact["score"] - cutoff for fact, cutoff in labeled]),
        "facts_at_3": sum(fact["rank"] <= 3 for fact, _ in labeled),
        "complete_questions_at_3": sum(
            all(fact["rank"] is not None and fact["rank"] <= 3 for fact in row["facts"]) for row in rows
        ),
    }


def plot(groups, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotted = ["Smoke test", "Expanded benchmark"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True, layout="constrained")
    for axis, name in zip(axes, plotted):
        rows = groups[name]
        data = [[r["top_3"][0] for r in rows], [r["top_3"][2] for r in rows],
                [f["score"] for r in rows for f in r["facts"] if f["score"] is not None]]
        bp = axis.boxplot(data, tick_labels=["Top hit", "Rank 3 cutoff", "Labeled evidence"],
                          patch_artist=True, widths=0.53, showfliers=False,
                          medianprops={"color": "#17212f", "linewidth": 1.7})
        for box, color in zip(bp["boxes"], ["#9cc3e6", "#c2d7e9", "#eba578"]):
            box.set_facecolor(color)
        rng = np.random.default_rng(8)
        for i, values in enumerate(data, 1):
            axis.scatter(i + rng.uniform(-0.18, 0.18, len(values)), values, s=10,
                         alpha=0.35, color="#253b4d", linewidths=0)
        axis.set_title(f"{name}  ·  {len(rows)} answerable questions", fontsize=12)
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Query-to-chunk cosine similarity")
    fig.suptitle("Cosine scores for retrieved chunks and labeled evidence", fontsize=16)
    fig.savefig(output / "cosine-similarity.png", dpi=175)
    plt.close(fig)

    labels = ["Smoke test", "Expanded: original robotics", "Expanded: additional robotics",
              "Expanded: language models"]
    fig, axis = plt.subplots(figsize=(10, 4.4), layout="constrained")
    rng = np.random.default_rng(8)
    for i, name in enumerate(labels):
        values = [f["score"] - r["top_3"][2] for r in groups[name] for f in r["facts"]
                  if f["score"] is not None]
        axis.scatter(values, i + rng.uniform(-0.19, 0.19, len(values)), alpha=0.55, s=16,
                     color="#346ea0", linewidths=0)
        axis.scatter(np.median(values), i, marker="D", s=55, color="#bc5427", zorder=3)
    axis.axvline(0, linestyle="--", linewidth=1, color="#24384a")
    axis.set(yticks=range(len(labels)), yticklabels=labels,
             xlabel="Best labeled evidence cosine score minus the rank-3 score",
             title="How close labeled evidence came to entering the prompt")
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.22)
    fig.savefig(output / "cosine-evidence-margin.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--robotics-transfer", type=Path)
    parser.add_argument("--language-models", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    groups = {}
    keys = ("original-robotics", "robotics-transfer", "language-models")
    for key, folder in zip(keys, (args.original, args.robotics_transfer, args.language_models)):
        if folder is None:
            continue
        chunks = sorted(load_corpus(folder), key=lambda chunk: chunk["paper"])
        vectors = create_embeddings(chunks, model)
        if key == "original-robotics":
            smoke = json.loads(Path(__file__).with_name("starter_cases.json").read_text())
            by_id = {c["id"]: c for c in smoke}
            for case in smoke:
                if "facts_from" in case:
                    case["facts"] = by_id[case["facts_from"]]["facts"]
            groups["Smoke test"] = measure(smoke, chunks, model, vectors)
        label = key.replace("-", " ") if key != "robotics-transfer" else "additional robotics"
        groups[f"Expanded: {label}"] = measure(load_cases(key), chunks, model, vectors)
    if args.robotics_transfer and args.language_models:
        groups["Expanded: new papers only"] = groups["Expanded: additional robotics"] + groups["Expanded: language models"]
        groups["Expanded benchmark"] = groups["Expanded: original robotics"] + groups["Expanded: new papers only"]
    summary = {name: summarize(rows) for name, rows in groups.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cosine-report.json").write_text(json.dumps({"summary": summary, "cases": groups}, indent=2) + "\n")
    if not args.no_plots:
        plot(groups, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

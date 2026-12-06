"""Measure the spread of cosine scores within each query's candidate set."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from benchmark_cases import load_cases
from evaluate_starter import matches
from ingest import create_embeddings, load_corpus


def stats(scores):
    return {
        "chunks": len(scores),
        "mean": float(scores.mean()),
        "variance": float(scores.var()),
        "sd": float(scores.std()),
        "min": float(scores.min()),
        "max": float(scores.max()),
    }


def quantiles(values):
    if not values:
        return None
    return dict(zip(("p25", "median", "p75"), np.quantile(values, [0.25, 0.5, 0.75]).tolist()))


def audit(group, cases, chunks, similarities, raw):
    papers = np.array([chunk["paper"] for chunk in chunks])
    paper_masks = {paper: papers == paper for paper in sorted(set(papers))}
    anchor_masks = {}
    results = []
    for case in cases:
        scores = similarities[case["question"]]
        excluded = case.get("exclude", [])
        eligible = ~np.isin(papers, excluded)
        order = np.flatnonzero(eligible)
        order = order[scores[order].argsort()[::-1]]
        rank = {int(index): i for i, index in enumerate(order, 1)}
        gold = []
        for fact in case["facts"]:
            key = fact["paper"], fact["anchor"], tuple(fact.get("alternates", []))
            if key not in anchor_masks:
                anchor_masks[key] = np.array([matches(fact, chunk) for chunk in chunks])
            relevant = anchor_masks[key] & eligible
            best = int(order[np.flatnonzero(relevant[order])[0]]) if relevant.any() else None
            gold.append({"paper": fact["paper"], "best_score": float(scores[best]) if best is not None else None,
                         "rank": rank[best] if best is not None else None})
        results.append({
            "group": group, "id": case["id"], "question": case["question"],
            "answerable": not excluded,
            "searchable_corpus": stats(scores[eligible]),
            "papers": {paper: {**stats(scores[mask]), "searchable": paper not in excluded}
                       for paper, mask in paper_masks.items()},
            "top_1": float(scores[order[0]]), "rank_3": float(scores[order[2]]),
            "facts": gold, "complete_top_3": all(fact["rank"] is not None and fact["rank"] <= 3 for fact in gold),
        })
        raw.writerows(
            (group, case["id"], case["question"], chunk["paper"], chunk["page"],
             i, rank.get(i, ""), float(scores[i]))
            for i, chunk in enumerate(chunks)
        )
    return results


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    return {
        "cases": len(rows), "answerable": len(answerable),
        "complete_top_3": sum(r["complete_top_3"] for r in answerable),
        "variance": quantiles([r["searchable_corpus"]["variance"] for r in answerable]),
        "sd": quantiles([r["searchable_corpus"]["sd"] for r in answerable]),
        "within_paper_sd": quantiles([p["sd"] for r in answerable for p in r["papers"].values()]),
        "sd_complete_top_3": quantiles([r["searchable_corpus"]["sd"] for r in answerable if r["complete_top_3"]]),
        "sd_incomplete_top_3": quantiles([r["searchable_corpus"]["sd"] for r in answerable if not r["complete_top_3"]]),
    }


def plot(groups, example, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(groups)
    rng = np.random.default_rng(70)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), layout="constrained")
    for i, name in enumerate(labels):
        rows = [r for r in groups[name] if r["answerable"]]
        for passed, color, label in [(True, "#268376", "All labels in top 3"),
                                     (False, "#ae5639", "At least one label missed")]:
            spread = [r["searchable_corpus"]["sd"] for r in rows if r["complete_top_3"] == passed]
            axes[0].scatter(spread, i + rng.uniform(-0.18, 0.18, len(spread)), s=20,
                            alpha=0.65, color=color, label=label if i == 0 else None, linewidths=0)
        spread = [p["sd"] for r in rows for p in r["papers"].values()]
        axes[1].boxplot(spread, positions=[i], orientation="horizontal", widths=0.58, showfliers=False,
                        medianprops={"color": "#3d6487", "linewidth": 2})
        axes[1].scatter(spread, i + rng.uniform(-0.16, 0.16, len(spread)), s=9,
                        color="#3d6487", alpha=0.28, linewidths=0)
    for axis, title in zip(axes, ("Within each query’s searchable corpus", "Within each query and paper")):
        axis.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Cosine-score standard deviation", title=title)
        axis.grid(axis="x", alpha=0.23)
        axis.invert_yaxis()
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Spread of query-to-chunk cosine scores")
    fig.savefig(output / "cosine-score-spread.png", dpi=175)
    plt.close(fig)

    scores, chunks, row = example
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    papers = np.array([c["paper"] for c in chunks])
    bins = np.linspace(scores.min(), scores.max(), 37)
    for paper in sorted(set(papers)):
        ax.hist(scores[papers == paper], bins=bins, histtype="step", linewidth=1.6, label=paper)
    evidence = [f["best_score"] for f in row["facts"] if f["best_score"] is not None]
    if evidence:
        ax.axvline(max(evidence), color="#a43d30", linewidth=2, linestyle="--", label="Best labeled evidence")
    ax.axvline(row["rank_3"], color="#26323c", linewidth=2, linestyle=":", label="Rank-3 cutoff")
    ax.set(xlabel="Query-to-chunk cosine score", ylabel="Number of chunks",
           title="Neural MP training question · all chunk scores")
    ax.legend(fontsize=9)
    fig.savefig(output / "neural-mp-score-histogram.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--robotics-transfer", type=Path)
    parser.add_argument("--language-models", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {}
    inputs = [
        ("original-robotics", "Expanded: original robotics", args.original),
        ("robotics-transfer", "Expanded: new robotics", args.robotics_transfer),
        ("language-models", "Expanded: language models", args.language_models),
    ]
    with gzip.open(args.output / "chunk-cosine-scores.csv.gz", "wt", encoding="utf-8", newline="") as file:
        raw = csv.writer(file)
        raw.writerow(("group", "id", "question", "paper", "page", "chunk_index", "searchable_rank", "cosine"))
        for key, label, directory in inputs:
            if directory is None:
                continue
            chunks = sorted(load_corpus(directory), key=lambda c: c["paper"])
            cases = load_cases(key)
            collections = {label: cases}
            if key == "original-robotics":
                smoke = json.loads(Path(__file__).with_name("starter_cases.json").read_text())
                by_id = {c["id"]: c for c in smoke}
                for case in smoke:
                    if "facts_from" in case:
                        case["facts"] = by_id[case["facts_from"]]["facts"]
                collections = {"Smoke test": smoke, **collections}
            questions = list(dict.fromkeys(c["question"] for cases in collections.values() for c in cases))
            vectors = create_embeddings(chunks, model)
            matrix = cosine_similarity(model.encode(questions), vectors)
            similarities = dict(zip(questions, matrix))
            for name, cases in collections.items():
                groups[name] = audit(name, cases, chunks, similarities, raw)
            if key == "original-robotics":
                row = next(r for r in groups["Smoke test"] if r["id"] == "neural-mp-training")
                example = similarities[row["question"]], chunks, row
    summaries = {name: summarize(rows) for name, rows in groups.items()}
    summaries["Expanded: all"] = summarize([r for name, rows in groups.items() if name != "Smoke test" for r in rows])
    report = {"summary": summaries, "queries": groups}
    (args.output / "cosine-spread-report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not args.no_plots:
        plot(groups, example, args.output)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

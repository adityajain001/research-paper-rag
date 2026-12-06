"""Sweep candidate depths with vector search, BM25, and a shared reranker."""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from benchmark_cases import load_cases
from evaluate_starter import matches
from ingest import create_embeddings, load_corpus

DEPTHS = (10, 20, 25, 40)
SETTINGS = [(3, 0), *((k, 0) for k in DEPTHS), *((0, k) for k in DEPTHS),
            *((k, k) for k in DEPTHS), (10, 25), (25, 10)]
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def keyword_scores(chunks, questions):
    vectorizer = CountVectorizer()
    documents = vectorizer.fit_transform([chunk["text"] for chunk in chunks]).astype(float)
    queries = vectorizer.transform(questions).sign()
    length = np.asarray(documents.sum(axis=1)).ravel()
    frequency = np.asarray((documents > 0).sum(axis=0)).ravel()
    idf = np.log1p((len(chunks) - frequency + 0.5) / (frequency + 0.5))
    weights = documents.tocoo()
    k1, b = 1.2, 0.75
    weights.data *= (k1 + 1) * idf[weights.col] / (
        weights.data + k1 * (1 - b + b * length[weights.row] / length.mean())
    )
    return (queries @ weights.tocsr().T).toarray()


def evidence_masks(cases, chunks):
    masks = {}
    for case in cases:
        for fact in case["facts"]:
            key = fact["paper"], fact["anchor"]
            if key not in masks:
                masks[key] = {i for i, chunk in enumerate(chunks) if matches(fact, chunk)}
                if not masks[key]:
                    raise ValueError(f"Evidence anchor missing from corpus: {key}")
    return masks


def audit(collection, directory, encoder, reranker):
    chunks = sorted(load_corpus(directory), key=lambda c: c["paper"])
    cases = [c for c in load_cases(collection) if not c.get("exclude")]
    questions = [c["question"] for c in cases]
    masks = evidence_masks(cases, chunks)
    vector = cosine_similarity(encoder.encode(questions), create_embeddings(chunks, encoder))
    keyword = keyword_scores(chunks, questions)
    rows = []
    for case, vector_row, keyword_row in zip(cases, vector, keyword):
        v_order = np.argsort(-vector_row, kind="stable").tolist()
        k_order = [i for i in np.argsort(-keyword_row, kind="stable").tolist() if keyword_row[i] > 0]
        union = list(dict.fromkeys(v_order[:max(DEPTHS)] + k_order[:max(DEPTHS)]))
        start = time.perf_counter()
        predictions = reranker.predict([(case["question"], chunks[i]["text"]) for i in union],
                                       batch_size=24, show_progress_bar=False)
        elapsed = time.perf_counter() - start
        reranked_scores = dict(zip(union, predictions))
        gold = [masks[f["paper"], f["anchor"]] for f in case["facts"]]
        settings = {}
        for v, k in SETTINGS:
            candidates = list(dict.fromkeys(v_order[:v] + k_order[:k]))
            top = candidates if (v, k) == (3, 0) else sorted(
                candidates, key=reranked_scores.__getitem__, reverse=True
            )[:3]
            settings[f"{v}+{k}"] = {
                "unique_candidates": len(candidates),
                "facts_in_pool": [bool(set(candidates) & evidence) for evidence in gold],
                "facts_at_3": [bool(set(top) & evidence) for evidence in gold],
            }
        rows.append({
            "collection": collection, "id": case["id"], "scenario": case["scenario"],
            "fact_count": len(gold), "settings": settings,
            "reranked_pairs": len(union), "reranking_seconds": elapsed,
            "best_vector_rank": [next(i for i, x in enumerate(v_order, 1) if x in g) for g in gold],
            "best_keyword_rank": [next((i for i, x in enumerate(k_order, 1) if x in g), None) for g in gold],
        })
        if len(rows) % 10 == 0:
            print(collection, len(rows), "of", len(cases), flush=True)
    return rows


def summarize(rows):
    result = {}
    for v, k in SETTINGS:
        key = f"{v}+{k}"
        items = [row["settings"][key] for row in rows]
        result[key] = {
            "questions": len(items),
            "facts": sum(len(item["facts_in_pool"]) for item in items),
            "mean_unique_candidates": float(np.mean([item["unique_candidates"] for item in items])),
            "complete_pool": sum(all(item["facts_in_pool"]) for item in items),
            "complete_top_3": sum(all(item["facts_at_3"]) for item in items),
            "facts_in_pool": sum(sum(item["facts_in_pool"]) for item in items),
            "facts_at_3": sum(sum(item["facts_at_3"]) for item in items),
        }
    return result


def plot(summary, output):
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey="row", layout="constrained")
    for column, (field, title) in enumerate((
        ("complete_pool", "Candidate pool"), ("complete_top_3", "Final three passages")
    )):
        for row, scenario in enumerate(("single-paper", "cross-paper")):
            axis = axes[row, column]
            measures = summary[scenario]
            for keys, label, color in (
                ([f"{k}+0" for k in DEPTHS], "Vector only", "#416da7"),
                ([f"0+{k}" for k in DEPTHS], "BM25 only", "#297f6b"),
                ([f"{k}+{k}" for k in DEPTHS], "Combined", "#b75531"),
            ):
                axis.plot([measures[k]["mean_unique_candidates"] for k in keys],
                          [100 * measures[k][field] / measures[k]["questions"] for k in keys],
                          "o-", color=color, label=label)
            baseline = measures["3+0"]
            axis.scatter(3, 100 * baseline[field] / baseline["questions"], marker="D",
                         color="#333333", label="Current vector top 3")
            axis.set_title(f"{scenario.capitalize()} · {title}")
            axis.grid(alpha=0.2)
            axis.set_ylim(0, 105)
    for axis in axes[1]:
        axis.set_xlabel("Mean number of unique candidates per question")
    for axis in axes[:, 0]:
        axis.set_ylabel("Questions with all labeled evidence (%)")
    axes[0, 0].legend(fontsize=8)
    figure.savefig(output / "candidate-coverage-sweep.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--robotics-transfer", type=Path, required=True)
    parser.add_argument("--language-models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    reranker = CrossEncoder(RERANKER, max_length=256, device="cpu")
    rows = []
    for collection, directory in (
        ("original-robotics", args.original), ("robotics-transfer", args.robotics_transfer),
        ("language-models", args.language_models),
    ):
        rows.extend(audit(collection, directory, encoder, reranker))
    summary = {"all": summarize(rows)}
    for scenario in ("single-paper", "cross-paper"):
        summary[scenario] = summarize([r for r in rows if r["scenario"] == scenario])
    for collection in ("original-robotics", "robotics-transfer", "language-models"):
        summary[collection] = summarize([r for r in rows if r["collection"] == collection])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "candidate-sweep.json").write_text(
        json.dumps({"summary": summary, "reranker": RERANKER, "cases": rows}, indent=2) + "\n"
    )
    plot(summary, args.output)
    for key, value in summary["all"].items():
        print(key, value)


if __name__ == "__main__":
    main()

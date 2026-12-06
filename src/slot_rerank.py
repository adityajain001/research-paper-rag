"""Compare global and per-subquestion ranking under a three-chunk budget."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from benchmark_cases import load_cases
from candidate_sweep import RERANKER, evidence_masks, keyword_scores
from ingest import create_embeddings, load_corpus


def pool(vector, keyword, depth):
    dense = [] if vector is None else np.argsort(-vector, kind="stable")[:depth].tolist()
    sparse = [i for i in np.argsort(-keyword, kind="stable").tolist() if keyword[i] > 0][:depth]
    return list(dict.fromkeys(dense + sparse))


def reserved_context(ranked, scores):
    left, right = ranked
    options = [(a, b) for a in left[:2] for b in right[:2] if a != b]
    a, b = max(options, key=lambda pair: (
        1 / (1 + left.index(pair[0])) + 1 / (1 + right.index(pair[1])),
        scores[0][pair[0]] + scores[1][pair[1]],
    ))
    remainder = [
        (rank, -scores[side][i], i)
        for side, ranking in enumerate(ranked)
        for rank, i in enumerate(ranking)
        if i not in (a, b)
    ]
    return [a, b, min(remainder)[2]]


def audit(collection, directory, encoder, reranker):
    chunks = sorted(load_corpus(directory), key=lambda c: c["paper"])
    cases = [c for c in load_cases(collection) if c["scenario"] == "cross-paper"]
    gold = evidence_masks(cases, chunks)
    texts = list(dict.fromkeys(
        text for case in cases for text in (case["question"], *case["subquestions"])
    ))
    v_scores = (
        cosine_similarity(encoder.encode(texts), create_embeddings(chunks, encoder))
        if encoder is not None else [None] * len(texts)
    )
    k_scores = keyword_scores(chunks, texts)
    search = dict(zip(texts, zip(v_scores, k_scores)))
    needed = defaultdict(set)
    inputs = []
    for case in cases:
        question = case["question"]
        parts = case["subquestions"]
        mixed = pool(*search[question], 40)
        split = [pool(*search[part], 20) for part in parts]
        needed[question].update(mixed)
        for part, candidates in zip(parts, split):
            needed[part].update(mixed)
            needed[part].update(candidates)
        inputs.append((case, mixed, split))

    # Reuse scores when multiple benchmark questions contain the same subquestion.
    pairs = [(query, index) for query, indices in needed.items() for index in sorted(indices)]
    logits = reranker.predict(
        [(query, chunks[index]["text"]) for query, index in pairs],
        batch_size=32, show_progress_bar=True,
    )
    scores = defaultdict(dict)
    for (query, index), logit in zip(pairs, logits):
        scores[query][index] = float(logit)
    rows = []
    for case, mixed, split in inputs:
        parts = case["subquestions"]
        part_scores = [scores[part] for part in parts]
        answers = [gold[f["paper"], f["anchor"]] for f in case["facts"]]
        baseline = sorted(mixed, key=scores[case["question"]].__getitem__, reverse=True)[:3]
        same_ranked = [sorted(mixed, key=score.__getitem__, reverse=True) for score in part_scores]
        split_ranked = [sorted(indices, key=score.__getitem__, reverse=True)
                        for indices, score in zip(split, part_scores)]
        methods = [
            ("global", [mixed, mixed], baseline),
            ("slots_same_pool", [mixed, mixed], reserved_context(same_ranked, part_scores)),
            ("slots_separate_search", split, reserved_context(split_ranked, part_scores)),
        ]
        if encoder is None:
            narrow = mixed[:20]
            narrow_ranked = [sorted(narrow, key=score.__getitem__, reverse=True) for score in part_scores]
            methods.extend([
                ("global_bm25_20", [narrow, narrow], sorted(
                    narrow, key=scores[case["question"]].__getitem__, reverse=True
                )[:3]),
                ("slots_same_pool_bm25_20", [narrow, narrow], reserved_context(narrow_ranked, part_scores)),
            ])
        results = {}
        for key, candidates, final in methods:
            unique = set().union(*candidates)
            results[key] = {
                "unique_candidates": len(unique),
                "pool_has_fact": [bool(evidence & unique) for evidence in answers],
                "assigned_pool_has_fact": [bool(evidence & set(indices))
                                           for evidence, indices in zip(answers, candidates)],
                "top3_has_fact": [bool(evidence & set(final)) for evidence in answers],
                "top3_passages": [{"paper": chunks[i]["paper"], "page": chunks[i]["page"],
                                    "chunk_index": i} for i in final],
            }
        rows.append({"id": case["id"], "collection": collection,
                     "question": case["question"], "subquestions": parts, "variants": results})
    print(collection, len(rows), "questions,", len(pairs), "distinct reranking pairs", flush=True)
    return rows


def summarize(rows):
    configs = rows[0]["variants"]
    return {
        key: {
            "questions": len(rows),
            "mean_unique_candidates": float(np.mean([
                r["variants"][key]["unique_candidates"] for r in rows
            ])),
            "complete_pool": sum(all(r["variants"][key]["pool_has_fact"]) for r in rows),
            "complete_assigned_pool": sum(all(r["variants"][key]["assigned_pool_has_fact"]) for r in rows),
            "complete_final_3": sum(all(r["variants"][key]["top3_has_fact"]) for r in rows),
            "facts_final_3": sum(sum(r["variants"][key]["top3_has_fact"]) for r in rows),
        } for key in configs
    }


def plot(report, output, bm25_only):
    stats = report["all"]
    labels = (
        ["BM25 40, global ranking", "BM25 40, reserved slots", "BM25 20 per part, separate search",
         "BM25 20, global ranking", "BM25 20, reserved slots"]
        if bm25_only else ["Global ranking", "Same pool, reserved slots", "Separate search, reserved slots"]
    )
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    ax.barh(y - 0.17, [x["complete_pool"] for x in stats.values()], height=0.31,
            color="#799ebd", label="Both facts in candidate pool")
    ax.barh(y + 0.17, [x["complete_final_3"] for x in stats.values()], height=0.31,
            color="#287556", label="Both facts in final three")
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 80), xlabel="Cross-paper questions (out of 80)",
           title="Coverage before and after selecting three passages")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    for container in ax.containers:
        ax.bar_label(container, padding=3)
    fig.savefig(output / "cross-paper-evidence-slots.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "robotics-transfer", "language-models", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = None if args.bm25_only else SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    reranker = CrossEncoder(RERANKER, max_length=256, device="cpu")
    rows = []
    groups = {}
    for name, directory in (
        ("original-robotics", args.original), ("robotics-transfer", args.robotics_transfer),
        ("language-models", args.language_models),
    ):
        group = audit(name, directory, model, reranker)
        groups[name] = summarize(group)
        rows.extend(group)
    groups["all"] = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cross-paper-slot-results.json").write_text(
        json.dumps({"candidate_search": "bm25" if args.bm25_only else "mixed",
                    "summary": groups, "cases": rows}, indent=2) + "\n"
    )
    plot(groups, args.output, args.bm25_only)
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    main()

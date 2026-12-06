"""Sweep whole-query and per-part candidate search for two-part questions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from benchmark_cases import load_cases
from candidate_sweep import RERANKER, SETTINGS, evidence_masks, keyword_scores
from ingest import create_embeddings, load_corpus


def candidate_lists(vector, keyword):
    return (np.argsort(-vector, kind="stable").tolist(),
            [i for i in np.argsort(-keyword, kind="stable").tolist() if keyword[i] > 0])


def pool(lists, vector_depth, keyword_depth):
    vector, keyword = lists
    return list(dict.fromkeys(vector[:vector_depth] + keyword[:keyword_depth]))


def context(ranked, scores):
    options = [(a, b) for a in ranked[0][:2] for b in ranked[1][:2] if a != b]
    if options:
        first, second = max(options, key=lambda pair: (
            sum(1 / (1 + ranked[side].index(index)) for side, index in enumerate(pair)),
            sum(scores[side][index] for side, index in enumerate(pair)),
        ))
        selected = [first, second]
    else:
        selected = list(dict.fromkeys(ranking[0] for ranking in ranked if ranking))
    remaining = sorted((rank, -scores[side][index], index)
                       for side, ranking in enumerate(ranked) for rank, index in enumerate(ranking))
    for _, _, index in remaining:
        if len(selected) == 3:
            break
        if index not in selected:
            selected.append(index)
    return selected


def audit(collection, directory, encoder, reranker):
    chunks = sorted(load_corpus(directory), key=lambda c: c["paper"])
    cases = [c for c in load_cases(collection) if c["scenario"] == "cross-paper"]
    gold = evidence_masks(cases, chunks)
    texts = list(dict.fromkeys(q for c in cases for q in (c["question"], *c["subquestions"])))
    vector = cosine_similarity(encoder.encode(texts), create_embeddings(chunks, encoder))
    keyword = keyword_scores(chunks, texts)
    lists = {q: candidate_lists(v, k) for q, v, k in zip(texts, vector, keyword)}
    needed = defaultdict(set)
    plans = []
    for case in cases:
        whole = lists[case["question"]]
        parts = [lists[q] for q in case["subquestions"]]
        settings = {}
        for v, k in SETTINGS:
            shared = pool(whole, v, k)
            # Share the original candidate budget across the two subqueries.
            split = [pool(part, (v + 1 - i) // 2, (k + i) // 2)
                     for i, part in enumerate(parts)]
            settings[f"{v}+{k}"] = ([shared, shared], split)
            for query, candidates in zip(case["subquestions"], split):
                needed[query].update(shared)
                needed[query].update(candidates)
        plans.append(settings)
    pairs = [(q, i) for q, indices in needed.items() for i in sorted(indices)]
    scores = defaultdict(dict)
    print(collection, len(cases), "questions,", len(pairs), "distinct reranking pairs", flush=True)
    predictions = reranker.predict([(q, chunks[i]["text"]) for q, i in pairs],
                                   batch_size=32, show_progress_bar=True)
    for (q, i), score in zip(pairs, predictions):
        scores[q][i] = float(score)
    output = []
    for case, settings in zip(cases, plans):
        facts = [gold[f["paper"], f["anchor"]] for f in case["facts"]]
        per_part_scores = [scores[q] for q in case["subquestions"]]
        results = {}
        for key, variants in settings.items():
            results[key] = {}
            for mode, pools in zip(("same_pool", "separate_search"), variants):
                ranked = [sorted(indices, key=score.__getitem__, reverse=True)
                          for indices, score in zip(pools, per_part_scores)]
                final = context(ranked, per_part_scores)
                candidates = set().union(*pools)
                results[key][mode] = {
                    "unique_candidates": len(candidates),
                    "facts_in_pool": [bool(candidates & labels) for labels in facts],
                    "facts_at_3": [bool(set(final) & labels) for labels in facts],
                    "top_3": [{"paper": chunks[i]["paper"], "page": chunks[i]["page"], "chunk_index": i}
                              for i in final],
                }
        output.append({"id": case["id"], "collection": collection, "question": case["question"],
                       "subquestions": case["subquestions"], "settings": results})
    return output


def summary(rows):
    out = {}
    for v, k in SETTINGS:
        key = f"{v}+{k}"
        out[key] = {}
        for mode in ("same_pool", "separate_search"):
            values = [r["settings"][key][mode] for r in rows]
            out[key][mode] = {
                "questions": len(rows),
                "mean_unique_candidates": float(np.mean([x["unique_candidates"] for x in values])),
                "complete_pool": sum(all(x["facts_in_pool"]) for x in values),
                "complete_final_3": sum(all(x["facts_at_3"]) for x in values),
                "facts_final_3": sum(sum(x["facts_at_3"]) for x in values),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "robotics-transfer", "language-models", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    reranker = CrossEncoder(RERANKER, max_length=256, device="cpu")
    rows = []
    for name, directory in (
        ("original-robotics", args.original), ("robotics-transfer", args.robotics_transfer),
        ("language-models", args.language_models),
    ):
        rows.extend(audit(name, directory, encoder, reranker))
    assert len(rows) == 80 and len({row["id"] for row in rows}) == 80
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary(rows), "cases": rows}
    (args.output / "cross-paper-depth-sweep.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

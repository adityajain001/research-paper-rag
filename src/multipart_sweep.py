"""Compare shared, separate, and targeted search on three- and four-part questions."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from benchmark_cases import load_cases
from candidate_sweep import RERANKER, evidence_masks, keyword_scores
from cross_paper_sweep import pool
from ingest import create_embeddings, load_corpus

METHODS = ("shared", "separate", "targeted")
LIMITS = (3, 4)


def build_cases(collection, singles, gold):
    rng = np.random.default_rng(731)
    by_paper = defaultdict(list)
    for case in singles:
        by_paper[case["facts"][0]["paper"]].append(case)

    def evidence(case):
        fact = case["facts"][0]
        return gold[fact["paper"], fact["anchor"]]

    def pack(items, layout, index):
        return {"id": f"{collection}-{len(items)}-{layout}-{index}",
                "layout": layout, "parts": [c["question"] for c in items],
                "facts": [c["facts"][0] for c in items], "exclude": []}

    cases = []
    for size in (3, 4):
        distributed = [list(values) for papers in itertools.combinations(by_paper, size)
                       for values in itertools.product(*(by_paper[p] for p in papers))]
        shared = [
            [a, b, *rest]
            for paper, values in by_paper.items()
            for a, b in itertools.combinations(values, 2)
            if evidence(a) & evidence(b)
            for others in itertools.combinations([p for p in by_paper if p != paper], size - 2)
            for rest in itertools.product(*(by_paper[p] for p in others))
        ]
        for layout, population in (("distributed", distributed), ("shared-passage", shared)):
            chosen = rng.choice(len(population), size=6, replace=False)
            group = [pack(population[i], layout, j + 1) for j, i in enumerate(chosen)]
            cases.extend(group)
            for parent in group[:2]:
                papers = [f["paper"] for f in parent["facts"]]
                excluded = next(p for p in papers if papers.count(p) == 1)
                cases.append({**parent, "id": parent["id"] + "-withheld", "exclude": [excluded]})
    return cases


def choose_passages(candidates, part_scores, threshold, limit):
    selected = []
    best = np.zeros(len(part_scores))
    # Convert relevance margins to a soft score, then reward newly supported parts.
    utility = {i: 1 / (1 + np.exp(-np.clip(
        [scores[i] - threshold for scores in part_scores], -30, 30
    ))) for i in candidates}
    for _ in range(min(limit, len(utility))):
        i = max(utility, key=lambda idx: (
            int(np.count_nonzero((utility[idx] >= 0.5) & (best < 0.5))),
            float(np.maximum(utility[idx] - best, 0).sum()),
        ))
        best = np.maximum(best, utility.pop(i))
        selected.append(i)
    return selected, (best >= 0.5).tolist()


def run_collection(collection, directory, encoder, reranker, threshold):
    chunks = sorted(load_corpus(directory), key=lambda c: c["paper"])
    singles = [c for c in load_cases(collection) if c["scenario"] == "single-paper"]
    gold = evidence_masks(singles, chunks)
    cases = build_cases(collection, singles, gold)
    questions = list(dict.fromkeys(q for case in cases for q in [" ".join(case["parts"]), *case["parts"]]))
    v_scores = cosine_similarity(encoder.encode(questions), create_embeddings(chunks, encoder))
    k_scores = keyword_scores(chunks, questions)
    search_scores = dict(zip(questions, zip(v_scores, k_scores)))
    papers = np.array([c["paper"] for c in chunks])
    search = {}

    def retrieve(question, excluded, depth):
        key = question, tuple(excluded), depth
        if key not in search:
            vector, keyword = search_scores[question]
            eligible = np.flatnonzero(~np.isin(papers, excluded))
            v = eligible[np.argsort(-vector[eligible], kind="stable")].tolist()
            k = [i for i in eligible[np.argsort(-keyword[eligible], kind="stable")].tolist()
                 if keyword[i] > 0]
            search[key] = pool((v, k), depth, depth)
        return search[key]

    plans = []
    needed = defaultdict(set)
    calibration = []
    if threshold is None:
        # Choose a gate using missing-source controls from the original corpus only.
        for case in singles:
            q = case["question"]
            negatives = retrieve(q, [case["facts"][0]["paper"]], 20)
            calibration.append((q, negatives))
            needed[q].update(negatives)
    for case in cases:
        parts = case["parts"]
        shared = retrieve(" ".join(parts), case["exclude"], 20)
        separate = [retrieve(question, case["exclude"], 10) for question in parts]
        possible = set(shared).union(*separate)
        for part in parts:
            needed[part].update(possible)
        plans.append((case, shared, separate))

    pairs = [(q, i) for q, indices in needed.items() for i in sorted(indices)]
    print(collection, len(cases), "cases,", len(pairs), "distinct reranking pairs", flush=True)
    logits = reranker.predict([(q, chunks[i]["text"]) for q, i in pairs],
                              batch_size=32, show_progress_bar=True)
    rerank_scores = defaultdict(dict)
    for (question, i), logit in zip(pairs, logits):
        rerank_scores[question][i] = float(logit)
    if threshold is None:
        threshold = float(np.quantile([max(rerank_scores[q][i] for i in indices)
                                       for q, indices in calibration], 0.9))
        print("Held-fixed support gate threshold:", threshold, flush=True)

    rows = []
    for case, shared, per_part in plans:
        parts = case["parts"]
        scores = [rerank_scores[q] for q in parts]
        followed = [i for i, score in enumerate(scores)
                    if max((score[j] for j in shared), default=float("-inf")) < threshold]
        separate = list(dict.fromkeys(itertools.chain.from_iterable(per_part)))
        targeted = list(dict.fromkeys(shared + list(itertools.chain.from_iterable(per_part[i] for i in followed))))
        facts = [gold[f["paper"], f["anchor"]] for f in case["facts"]]
        available = [f["paper"] not in case["exclude"] for f in case["facts"]]
        variants = {}
        for method, candidates, searches in (
            ("shared", shared, 1), ("separate", separate, len(parts)), ("targeted", targeted, 1 + len(followed))
        ):
            variants[method] = {
                "searches": searches, "candidates": len(candidates),
                "reranker_pairs": len(candidates) * len(parts),
                "pool_support": [bool(set(candidates) & fact) for fact in facts],
            }
            for limit in LIMITS:
                selected, predicted = choose_passages(candidates, scores, threshold, limit)
                variants[method][f"limit_{limit}"] = {
                    "support": [bool(set(selected) & fact) for fact in facts],
                    "predicted_support": predicted,
                    "passages": [{"paper": chunks[i]["paper"], "page": chunks[i]["page"],
                                   "chunk_index": i} for i in selected],
                }
        rows.append({**case, "collection": collection, "available": available,
                     "targeted_parts": followed, "variants": variants})
    return rows, threshold


def summarize(rows):
    answerable = [r for r in rows if not r["exclude"]]
    controls = [r for r in rows if r["exclude"]]
    out = {}
    for method in METHODS:
        variants = [r["variants"][method] for r in answerable]
        if not variants:
            continue
        out[method] = {
            "answerable": len(answerable),
            "facts": sum(len(r["facts"]) for r in answerable),
            "complete_pool": sum(all(v["pool_support"]) for v in variants),
            "mean_searches": float(np.mean([v["searches"] for v in variants])),
            "mean_reranker_pairs": float(np.mean([v["reranker_pairs"] for v in variants])),
        }
        for limit in LIMITS:
            key = f"limit_{limit}"
            out[method][key] = {
                "complete_context": sum(all(v[key]["support"]) for v in variants),
                "facts_in_context": sum(sum(v[key]["support"]) for v in variants),
                "missing_controls": len(controls),
                "missing_parts_flagged": sum(
                    not prediction for r in controls
                    for prediction, available in zip(r["variants"][method][key]["predicted_support"], r["available"])
                    if not available
                ),
                "available_control_facts_in_context": sum(
                    found for r in controls
                    for found, available in zip(r["variants"][method][key]["support"], r["available"])
                    if available
                ),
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
    threshold = None
    for name, directory in (
        ("original-robotics", args.original), ("robotics-transfer", args.robotics_transfer),
        ("language-models", args.language_models),
    ):
        group, threshold = run_collection(name, directory, encoder, reranker, threshold)
        rows.extend(group)
    assert len(rows) == len({r["id"] for r in rows}) == 96
    holdout = [r for r in rows if r["collection"] != "original-robotics"]
    summaries = {"heldout_collections": summarize(holdout), "all_collections": summarize(rows)}
    for size in (3, 4):
        for layout in ("distributed", "shared-passage"):
            summaries[f"heldout_{size}_{layout}"] = summarize([
                r for r in holdout if len(r["parts"]) == size and r["layout"] == layout
            ])
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"gate_threshold": threshold, "summary": summaries, "cases": rows}
    (args.output / "multipart-experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()

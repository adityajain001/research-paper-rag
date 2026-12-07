"""Retrieve for natural questions with optional evidence-driven follow-ups."""

import argparse
import json
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from candidate_sweep import RERANKER, keyword_scores
from cross_paper_sweep import candidate_lists, pool
from ingest import create_embeddings, load_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("robotics-transfer", "language-models", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--followups", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    reranker = CrossEncoder(RERANKER, max_length=256, device="cpu")
    cases = json.loads(Path(__file__).with_name("natural_questions.json").read_text())
    followups = json.loads(args.followups.read_text()) if args.followups else {}
    output = []
    for group, directory in (
        ("robotics-transfer", args.robotics_transfer), ("language-models", args.language_models)
    ):
        chunks = sorted(load_corpus(directory), key=lambda c: c["paper"])
        cases_here = [c for c in cases if c["collection"] == group and (not args.followups or followups.get(c["id"]))]
        if not cases_here:
            continue
        queries_by_case = {c["id"]: [c["question"], *followups.get(c["id"], [])] for c in cases_here}
        queries = list(dict.fromkeys(q for group_queries in queries_by_case.values() for q in group_queries))
        vectors = cosine_similarity(model.encode(queries), create_embeddings(chunks, model))
        lexical = keyword_scores(chunks, queries)
        lists = {}
        for query, vector, keyword in zip(queries, vectors, lexical):
            candidates = pool(candidate_lists(vector, keyword), 20, 20)
            scores = reranker.predict([(query, chunks[i]["text"]) for i in candidates],
                                      batch_size=24, show_progress_bar=False)
            lists[query] = sorted(zip(candidates, map(float, scores)), key=lambda p: p[1], reverse=True)
        for case in cases_here:
            queries_for_case = queries_by_case[case["id"]]
            ranks = {}
            for q in queries_for_case:
                for rank, (i, score) in enumerate(lists[q], 1):
                    ranks.setdefault(i, []).append({"query": q, "rank": rank, "relevance_score": score})
            def priority(index):
                contributions = [1 / (4 + r["rank"]) for r in ranks[index]]
                return max(contributions) + 0.15 * (sum(contributions) - max(contributions))
            ordered = sorted(ranks, key=priority, reverse=True)[:4]
            output.append({
                "id": case["id"], "question": case["question"], "queries": queries_for_case,
                "candidate_count": len(ranks),
                "passages": [{"id": f"P{j}", **chunks[i], "ranking": ranks[i]}
                             for j, i in enumerate(ordered, 1)],
            })
            print(case["id"], len(queries_for_case), len(ranks), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

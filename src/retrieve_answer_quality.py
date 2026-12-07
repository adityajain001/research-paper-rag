"""Run the app's default retrieval over the bounded answer-evaluation sample."""

import argparse
import csv
import json
from pathlib import Path

import torch

from ingest import load_corpus
from keyword_retrieval import BM25Index, load_reranker
from rag import build_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("robotics-transfer", "language-models", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with Path(__file__).with_name("answer_quality_cases.tsv").open() as file:
        rows = [row + [""] * (5 - len(row)) for row in csv.reader(file, delimiter="\t")]
    assert len(rows) == len({row[2] for row in rows}) == 40
    reranker = load_reranker()
    records = []
    for collection, directory in (("robotics-transfer", args.robotics_transfer),
                                  ("language-models", args.language_models)):
        chunks = sorted(load_corpus(directory), key=lambda c: c["paper"])
        index = BM25Index(chunks)
        for number, (group, kind, question, facts, gaps) in enumerate(rows, 1):
            if group != collection:
                continue
            candidates = index.candidates(question)
            top = index.rerank(question, candidates, reranker)
            records.append({"id": f"Q{number:02}", "collection": group, "kind": kind,
                            "question": question, "facts": [facts] if facts else [],
                            "gaps": [gaps] if gaps else [], "context": build_context(top, chunks),
                            "passages": [{"paper": chunks[i]["paper"], "page": chunks[i]["page"],
                                          "text": chunks[i]["text"]} for i in top]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Deterministic benchmark collections backed by independently labeled facts."""

import csv
from itertools import combinations
from pathlib import Path

# Each group is indexed separately so another group's papers cannot supply answers.
COLLECTIONS = {
    "original-robotics": ("factr", "VIPRA", "ManipGen", "Neural_MP"),
    "robotics-transfer": ("RT1", "RT2", "Octo", "OpenVLA"),
    "language-models": ("BERT", "T5", "GPT3", "GPT4"),
}
EXTRA_PAIRS = {"original-robotics": 0, "robotics-transfer": 1, "language-models": 1}


def load_cases(collection):
    papers = COLLECTIONS[collection]
    with Path(__file__).with_name("benchmark_facts.tsv").open(encoding="utf-8") as file:
        facts = {paper: [] for paper in papers}
        for paper, question, anchor, expected in csv.reader(file, delimiter="\t"):
            if paper in facts:
                facts[paper].append((question, {"paper": paper, "anchor": anchor, "expected": expected}))
    if any(len(entries) != 5 for entries in facts.values()):
        raise ValueError(f"Expected five independently labeled facts per paper in {collection}")

    cases = []
    for paper in papers:
        for index, (question, fact) in enumerate(facts[paper], 1):
            cases.append({
                "id": f"{collection}-single-{paper}-{index}",
                "question": question,
                "facts": [fact],
                "scenario": "single-paper",
            })

    # Sample each paper pair and rotate fact assignments across pairs.
    pairs = []
    for pair_index, (left, right) in enumerate(combinations(papers, 2)):
        count = 5 if pair_index < 2 + EXTRA_PAIRS[collection] else 4
        for index in range(count):
            question_a, fact_a = facts[left][(index + pair_index) % 5]
            question_b, fact_b = facts[right][(2 * index + pair_index) % 5]
            pairs.append({
                "id": f"{collection}-cross-{left}-{right}-{index + 1}",
                "question": f"{question_a} {question_b}",
                "subquestions": [question_a, question_b],
                "facts": [fact_a, fact_b],
                "scenario": "cross-paper",
            })

    # Paired controls retain question wording and change what the corpus contains.
    missing = [
        {
            **case,
            "id": case["id"].replace("-single-", "-missing-"),
            "exclude": [case["facts"][0]["paper"]],
            "scenario": "withheld-paper",
        }
        for index, case in enumerate(cases) if index % 2 == 0
    ]
    partial = [
        {
            **case,
            "id": case["id"].replace("-cross-", "-partial-"),
            "exclude": [case["facts"][index % 2]["paper"]],
            "scenario": "partial-evidence",
        }
        for index, case in enumerate(pairs[::2][:10])
    ]
    return [*cases, *pairs, *missing, *partial]

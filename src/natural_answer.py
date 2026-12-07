"""Answer using only retrieved passages and record explicit evidence gaps."""

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from evaluate_starter import normalize
from rag import DEFAULT_MODEL, generate_answer

DISPLAY_STATUS = {
    "supported": "Citations provided",
    "partial": "Partial evidence found",
    "not_found": "Supporting evidence not found in retrieved passages",
}

PROMPT = """Answer the user question from the supplied PDF passages only.
Break the request into the claims that matter to answer it; no fixed part count.
Use prose-sized, directly relevant claims, not general background. Identify
which paper or system a quote is about. A mention, citation, unrelated baseline
or a result for a different protocol is not evidence for the requested claim.
If a comparison is requested, separate comparable results from differences in
tasks, datasets or metrics. Each claim must include one exact short quotation
from its passage, and may include additional quotations if needed.
If part of the request is unsupported, explicitly say which detail was not
found in these passages. Do not infer that the entire document lacks it. A
statement that a detail was withheld or not disclosed is evidence for that
limitation, not a value for the missing detail. Never give a confidence number.
For a material evidence gap, propose at most two focused follow-up search queries
using terms from the question and context. Leave this list empty if complete.
If no part is supported, return no claims and describe the missing evidence.
Return only JSON, using this format:
{"claims":[{"text":"supported answer sentence","citations":[{"passage":"P1","quote":"exact supporting words"}]}],"gaps":["requested detail not found"],"followup_queries":["focused search query"]}
"""


def citation_text_forms(text):
    text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"}))
    wrap = r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)"
    return {normalize(text), normalize(re.sub(wrap, "-", text)), normalize(re.sub(wrap, "", text))}


def quote_present(quote, passage):
    return any(q and q in p for q in citation_text_forms(quote) for p in citation_text_forms(passage))


def evaluate_response(item, content):
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content.strip(), flags=re.I)
    data = json.loads(raw)
    claims = data.get("claims", [])
    gaps = data.get("gaps", [])
    followups = data.get("followup_queries", [])
    if not all(isinstance(x, list) for x in (claims, gaps, followups)):
        raise ValueError("Invalid response structure")
    passages = {p["id"]: p for p in item["passages"]}
    accepted = []
    discarded = []
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
            continue
        citations = claim.get("citations", [])
        if citations and all(isinstance(c, dict) and c.get("passage") in passages
            and isinstance(c.get("quote"), str) and quote_present(c["quote"], passages[c["passage"]]["text"]) for c in citations):
            accepted.append(claim)
        else:
            discarded.append(claim["text"])
    gaps = [g.strip() for g in gaps if isinstance(g, str) and g.strip()]
    if discarded:
        gaps.append("Some proposed claims lacked a verifiable quotation in the retrieved passages.")
    if not accepted and not gaps:
        gaps.append("The retrieved passages did not support an answer I could verify.")
    status = "partial" if accepted and gaps else "supported" if accepted else "not_found"
    followups = list(dict.fromkeys(q.strip() for q in followups if isinstance(q, str) and q.strip()))[:2]
    answer = [
        claim["text"] + " " + " ".join(
            f"[{passages[c['passage']]['paper']}, p. {passages[c['passage']]['page']}]"
            for c in claim["citations"]
        ) for claim in accepted
    ]
    if gaps:
        answer.append("Evidence not found in the retrieved passages: " + " ".join(gaps))
    return {"status": status, "display_status": DISPLAY_STATUS[status],
            "claims": accepted, "gaps": gaps,
            "followup_queries": followups if gaps else [], "discarded": discarded,
            "answer": "\n\n".join(answer)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "env-file", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    load_dotenv(args.env_file)
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        parser.error("OPENROUTER_API_KEY is missing")
    items = json.loads(args.input.read_text())
    lock = threading.Lock()
    next_call = 0.0

    def run(item):
        nonlocal next_call
        passages = [{k: p[k] for k in ("id", "paper", "page", "text")} for p in item["passages"]]
        prompt = PROMPT
        if args.final:
            prompt += "\nThis is the final answer, so leave followup_queries empty.\n"
        prompt += "\n" + json.dumps({"question": item["question"], "passages": passages}, ensure_ascii=False)
        record = {"id": item["id"], "question": item["question"], "queries": item["queries"]}
        for attempt in range(2):
            with lock:
                time.sleep(max(0, next_call - time.monotonic()))
                next_call = time.monotonic() + 3.3
            try:
                status, model, answer = generate_answer(prompt, DEFAULT_MODEL, key, timeout=85)
                record.update(http_status=status, model=model)
                if status == 429 and attempt == 0:
                    time.sleep(35)
                    continue
                if status != 200 or model != DEFAULT_MODEL or not isinstance(answer, str):
                    raise ValueError(f"No usable pinned-model response (HTTP {status})")
                record["raw"] = answer
                record["result"] = evaluate_response(item, answer)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                record["error"] = str(exc)
            break
        print(item["id"], record.get("result", {}).get("status", record.get("error")), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=3) as executor:
        records = list(executor.map(run, items))
    args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

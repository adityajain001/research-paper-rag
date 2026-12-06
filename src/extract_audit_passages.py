"""Extract the exact passages selected in the multipart retrieval audit."""

import argparse
import json
from pathlib import Path

from ingest import load_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = json.loads(Path(__file__).with_name("evidence_audit_sample.json").read_text())
    for collection in sorted({item["collection"] for item in samples}):
        chunks = sorted(load_corpus(args.corpora / collection), key=lambda c: c["paper"])
        for sample in samples:
            if sample["collection"] != collection:
                continue
            for passage in sample["passages"]:
                chunk = chunks[passage["chunk_index"]]
                if (passage["paper"], passage["page"]) != (chunk["paper"], chunk["page"]):
                    raise ValueError(f"Corpus passage differs for {sample['id']}")
                passage["text"] = chunk["text"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

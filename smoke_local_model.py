"""Run a six-case end-to-end local integration check, never export row data."""
import argparse
import collections
import csv
import json
from pathlib import Path

from local_review import review


def smoke(sample, endpoint, model):
    with sample.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    counts = collections.Counter(r["issue"] for r in rows if r["date"] < "2025-07-01")
    routes = [label for label, _ in counts.most_common(4)]
    chosen = sorted((r for r in rows if r["date"] >= "2025-10-01"), key=lambda r: r["id"])[:6]
    result = collections.Counter()
    for r in chosen:
        response = review(r["text"], routes, endpoint, model)
        result[response["status"]] += 1
        if "reason" in response:
            result[response["reason"]] += 1
    return {"cases": len(chosen), "outcomes": dict(result)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", type=Path)
    p.add_argument("--endpoint", default="http://127.0.0.1:18085/v1/chat/completions")
    p.add_argument("--model", default="local-qwen")
    args = p.parse_args()
    print(json.dumps(smoke(args.sample, args.endpoint, args.model), indent=2))

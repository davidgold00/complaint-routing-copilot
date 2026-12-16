"""Audit question frequency on the frozen archive; not a routing outcome test."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from benchmark import load
from clarification import choose_question
from workbench import SCHEMA
from build_sample import scrub


def audit(model, test):
    eligible = [x for row in test if len((x := scrub(row["text"])).split()) >= 8]
    counts = Counter()
    for start in range(0, len(eligible), 256):
        for probs in model.predict_proba(eligible[start:start + 256]):
            top = np.argsort(-probs, kind="stable")[:3]
            result = choose_question([{"route": str(model.classes_[j]),
                                       "model_score": float(probs[j])} for j in top])
            counts[result.get("question_id", result.get("reason"))] += 1
    abstained = sum(counts[k] for k in ("one_route_leads", "no_supported_close_pair",
                                        "insufficient_candidates"))
    return {"scope":"Question suggestions only; no independent dispositions or actual follow-ups",
            "test_cases":len(test), "short_intakes_in_both_arms":len(test)-len(eligible),
            "static_prompts_on_eligible_intakes":len(eligible),
            "adaptive_prompts_on_eligible_intakes":len(eligible)-abstained,
            "adaptive_outcomes":dict(sorted(counts.items()))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", type=Path)
    p.add_argument("--cache", default=".local/workbench.joblib",
                   help="Only load a trusted cache from workbench.py fit")
    args = p.parse_args()
    cached = joblib.load(args.cache)
    if cached["schema"] != SCHEMA:
        p.error("Unsupported cache format; rebuild locally")
    (_, _, test), _ = load(args.sample)
    result = audit(cached["model"], test)
    with args.sample.open("rb") as stream:
        result["sample_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps(result, indent=2))

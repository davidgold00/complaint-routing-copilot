"""Score a paired, blinded clarification replay. Writes only aggregate counts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

ARMS = ("static", "adaptive")


def summarize(rows):
    """Each pair shares the independent gold set; the reviewer can leave a case open."""
    pairs = defaultdict(dict)
    for row in rows:
        case, arm, gold, asked, route = (row[k] for k in
                                         ("case", "arm", "gold", "asked", "route"))
        if (not isinstance(case, str) or not case or arm not in ARMS or arm in pairs[case]
                or not isinstance(gold, list) or not all(isinstance(s, str) and s for s in gold)
                or type(asked) is not bool or not (route is None or isinstance(route, str) and route)
                ):
            raise ValueError("Malformed or duplicate trial row")
        pairs[case][arm] = (frozenset(gold), asked, route)
    if not pairs:
        raise ValueError("At least one matched case is required")
    stats = {arm: dict(asked=0, unresolved=0, correct=0, wrong=0,
                       unresolved_with_supported_route=0, correct_abstentions=0) for arm in ARMS}
    for pair in pairs.values():
        if set(pair) != set(ARMS) or pair["static"][0] != pair["adaptive"][0]:
            raise ValueError("Each case needs both arms and identical gold routes")
        for arm in ARMS:
            gold, asked, route = pair[arm]
            stats[arm]["asked"] += asked
            stats[arm]["unresolved"] += route is None
            stats[arm]["unresolved_with_supported_route"] += route is None and bool(gold)
            stats[arm]["correct_abstentions"] += route is None and not gold
            stats[arm]["correct"] += (route in gold if gold else route is None)
            stats[arm]["wrong"] += route is not None and route not in gold
    base, new = (stats[arm] for arm in ARMS)
    benefit = (base["unresolved"] - new["unresolved"]) / base["unresolved"] if base["unresolved"] else None
    return {"matched_cases":len(pairs), "counts":stats, "relative_unresolved_reduction":benefit,
            "point_estimate_meets_all_gates":
                benefit is not None and benefit >= .20 and new["asked"] <= base["asked"]
                and new["correct"] >= base["correct"] and new["wrong"] <= base["wrong"]}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path, help="Local JSONL; only aggregate results are printed")
    args=p.parse_args()
    with args.trial.open(encoding="utf-8") as f:
        print(json.dumps(summarize(json.loads(line) for line in f if line.strip()),indent=2))

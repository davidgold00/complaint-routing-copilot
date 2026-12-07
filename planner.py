"""Convert the frozen policy replay into a queue planning brief; no packages needed."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def queue_plan(replay, volume):
    if not isinstance(volume,int) or isinstance(volume,bool) or volume<1:
        raise ValueError("Volume must be a positive integer.")
    total = replay["split_rows"]["test"]
    plans = []
    for floor,pair in replay["operating_points"].items():
        for key in ("tfidf_logistic","evidence_router"):
            m = pair[key]["test"]
            accepted, agreed = m["accepted"],m["agreed"]
            plans.append({"validation_target":float(floor),"policy":key,
                          "suggestions": accepted*volume/total,
                          "suggestions_that_disagree":(accepted-agreed)*volume/total,
                          "no_suggestion":(total-accepted)*volume/total})
    return plans


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume",type=int,default=1000,help="Scale replay rates to this many complaints")
    args=p.parse_args()
    replay=json.loads((ROOT/"results/benchmark.json").read_text())
    try:
        plans=queue_plan(replay,args.volume)
    except ValueError as exc:
        p.error(str(exc))
    print(f"PLANNING BRIEF | {args.volume:,} cases at historical replay rates (rounded)")
    print("No automatic routing. Every complaint stays under human review.")
    print("Floor is the validation agreement target. Mismatch is against the recorded issue only.\n")
    print(f"{'Floor':>6}  {'Policy':<19} {'Suggestions':>12} {'Mismatches':>11} {'No suggestion':>13}")
    for row in plans:
        print(f"{row['validation_target']:>5.0%}  {row['policy']:<19} {row['suggestions']:>12,.0f} "
              f"{row['suggestions_that_disagree']:>11,.0f} {row['no_suggestion']:>13,.0f}")
    print("\nNo single-route suggestion at this threshold. The human-review workbench still offers a candidate menu.")
    if not replay["operating_points"]["0.95"]["target_met"]:
        print("Decision: the strict policy missed its release target. Do not automate; use the reviewer shortlist.")


if __name__=="__main__":
    main()

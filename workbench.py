"""Human-first complaint review. No tickets are written and intake text is not saved."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np

from benchmark import SAFE, day_ci, load, models
from build_sample import scrub
from clarification import choose_question
from local_review import review as ai_review

SCHEMA = "human-review-1"
REVIEW_QUESTIONS = {
    "Problem with a purchase shown on your statement":
        "Is the reported issue a purchase the customer does not recognize, a duplicate charge, or a merchant dispute?",
    "Fees or interest":
        "Is the disputed item a fee or interest charge rather than a merchant purchase?",
    "Getting a credit card":
        "Is the complaint about applying for a new card or using an existing one?",
    "Problem when making payments":
        "Is there a missing, delayed, or misapplied payment, rather than a disputed purchase?",
    "Closing your account":
        "Did the customer ask to close the account, or is the complaint about a closure they did not request?",
    "Problem with a company's investigation into an existing problem":
        "Is the requested resolution a review of a prior investigation rather than an initial dispute?",
}



def candidates(model, text, *, with_scores=False):
    """Rank a small menu and point to model-supporting words, not verified facts."""
    features = model[0].transform([text]).tocsr()[0]
    word = dict(model[0].transformer_list)["word"]
    probs = model[1].predict_proba(features)[0]
    idx = np.argsort(-probs, kind="stable")[:3]
    allow = {j: token for token, j in word.vocabulary_.items() if token in SAFE}
    cards = []
    for c in idx:
        weights = model[1].coef_
        beta = weights[c] if len(weights) > 1 else weights[0] * (1 if c else -1)
        support = sorted(((float(v * beta[j]), allow[j]) for j, v in zip(features.indices, features.data)
                          if j in allow and beta[j] * v > 0), reverse=True)[:3]
        cards.append({"route": str(model.classes_[c]),
                      "model_support_terms": [token for _, token in support]})
        if with_scores:
            cards[-1]["model_score"] = float(probs[c])
    return cards


def hit_at_k(probs, classes, labels, k):
    top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    return (classes[top] == labels[:, None]).any(axis=1)


def fit(sample, out, cache):
    (train, _, test), _ = load(sample)
    xtr = [r["text"] for r in train]
    ytr = [r["issue"] for r in train]
    yt = np.array([r["issue"] for r in test])
    classifier, _ = models()
    classifier.fit(xtr,ytr)
    probs = classifier.predict_proba([r["text"] for r in test])
    days = [r["date"] for r in test]
    popular = [y for y, _ in collections.Counter(ytr).most_common(3)]
    summary = {}
    for k in (1,2,3):
        ml = hit_at_k(probs,classifier.classes_,yt,k)
        freq = np.isin(yt,popular[:k])
        diff = ml.astype(int)-freq.astype(int)
        summary[str(k)] = {"model_matches": int(ml.sum()), "frequency_matches": int(freq.sum()),
                           "model_label_recall": float(ml.mean()), "frequency_label_recall":float(freq.mean()),
                           "difference_day_bootstrap95":day_ci(diff,days)}
    with sample.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    result = {"scope":"Exploratory reviewer shortlist, not autonomous routing", "sample_sha256":digest,
              "train_rows":len(train),"test_rows":len(test),"route_menu_size":len(classifier.classes_),
              "test_date_min":min(days),"test_date_max":max(days),"by_shortlist_size":summary}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    if cache:
        cache.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        # Models may contain terms learned from public narratives. Never distribute this file.
        import os
        fd=os.open(cache,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
        with os.fdopen(fd,"wb") as stream:
            joblib.dump({"schema":SCHEMA,"model":classifier},stream)
    print(json.dumps(result,indent=2))


def make_card(text, model, ai=None, *, policy="adaptive", already_clear=False):
    if policy not in {"adaptive", "static"}:
        raise ValueError("Unknown clarification policy")
    clean=scrub(text)
    action="manual_review"
    if len(clean.split())<8:
        return {"status":action,"reason":"insufficient_narrative","candidates":[],"next_step":"Request a clearer account of the issue."}
    ranked=candidates(model,clean,with_scores=True)
    card={"status":action,"candidates":[{k:v for k,v in r.items() if k != "model_score"} for r in ranked],
          "next_step":"Verify the issue, choose a specialist route or request clarification. No route is assigned."}
    if policy == "adaptive":
        card["clarification"] = choose_question(ranked, already_clear=already_clear)
    elif ranked:
        card["suggested_clarification"] = REVIEW_QUESTIONS.get(
            ranked[0]["route"], "What is the main issue the customer wants resolved?")
    if ai:
        card["local_evidence_check"]=ai(clean,[r["route"] for r in ranked])
        card["offset_basis"]="scrubbed narrative, zero-based"
    return card


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("fit",help="Train on archived narratives and audit top-k on the historical holdout")
    q.add_argument("sample",type=Path)
    q.add_argument("--out",type=Path,default=Path("results/shortlist.json"))
    q.add_argument("--cache",type=Path,default=Path(".local/workbench.joblib"))
    r=sub.add_parser("review",help="Read one narrative from standard input; send no tickets")
    r.add_argument("--cache",type=Path,default=Path(".local/workbench.joblib"))
    r.add_argument("--policy",choices=("adaptive","static"),default="adaptive",
                   help="Compare adaptive clarification with the original static prompt")
    r.add_argument("--already-clear",action="store_true",help="Skip adaptive follow-up when the issue is already clear")
    r.add_argument("--ai",action="store_true",help="Opt in to a local-only LLM evidence check")
    r.add_argument("--model",default="local-qwen")
    args=p.parse_args()
    if args.command=="fit":
        fit(args.sample,args.out,args.cache)
        return
    if not args.cache.is_file():
        p.error("Run workbench.py fit first to build a trusted local model cache.")
    model=joblib.load(args.cache) # Only load a cache generated locally by the fit command.
    if model["schema"]!=SCHEMA:
        p.error("Unsupported cache format; rebuild locally.")
    helper=(lambda text,routes:ai_review(text,routes,"http://127.0.0.1:18085/v1/chat/completions",args.model)) if args.ai else None
    print(json.dumps(make_card(sys.stdin.read(8000),model["model"],helper,policy=args.policy,
                                    already_clear=args.already_clear),indent=2))


if __name__=="__main__":
    main()

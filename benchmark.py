"""Time-held-out selective routing evaluation; writes aggregate metrics only."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from build_sample import scrub

TARGET, UPLIFT, MIN_N = .95, .10, 50
TRAIN_END, VAL_END = "2025-07-01", "2025-10-01"
TOK = re.compile(r"\b[a-z]{2,}\b")
SAFE = set("account annual application approval apr authorized balance billed billing card cash closed collection charge charged charges credit decline denied dispute disputed due duplicate fee fees fraud fraudulent interest limit late lost merchant payment payments purchase purchases refund refunds replacement rewards statement stolen transfer unauthorized withdrawal bonus promotion promotional rate identity posted autopay".split())


def load(path):
    bins = [[], [], []]
    ids, texts = set(), set()
    dupes = 0
    with path.open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: (row["date"], row["id"]))
    for row in rows:
        d, i, y, x = (row[key] for key in ("date", "id", "issue", "text"))
        if not ("2025-01-01" <= d < "2026-01-01") or not all((i, y, x)):
            raise ValueError("Unexpected cohort row")
        digest = hashlib.sha256(" ".join(TOK.findall(x)).encode()).digest()
        if i in ids or digest in texts:
            dupes += 1
            continue
        ids.add(i)
        texts.add(digest)
        bins[0 if d < TRAIN_END else 1 if d < VAL_END else 2].append(row)
    if not all(bins):
        raise ValueError("Missing temporal split")
    return bins, dupes


def models():
    def word():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=45000, sublinear_tf=True)

    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4,
                           max_features=65000, sublinear_tf=True)
    return (make_pipeline(FeatureUnion([("word", word()), ("char", char)]),
                          LogisticRegression(C=8, max_iter=350)),
            make_pipeline(word(), LinearSVC(C=1)))


def evidence(second, texts, best):
    vec, svc = second.steps[0][1], second.steps[1][1]
    mat = vec.transform(texts).tocsr()
    coef = svc.coef_
    allow = {j: key for key, j in vec.vocabulary_.items() if key in SAFE}
    choices = []
    for i, c in enumerate(best):
        weights = coef[c] if len(coef) > 1 else coef[0] * (1 if c else -1)
        row = mat[i]
        terms = sorted(((float(v * weights[j]), allow[j])
                        for j, v in zip(row.indices, row.data) if j in allow and weights[j] > 0),
                       reverse=True)
        spans = []
        for _, term in terms[:2]:
            match = re.search(r"\b" + re.escape(term) + r"\b", texts[i])
            if match:
                spans.append(list(match.span()))
        choices.append(spans)
    return choices


def predict(fitted, texts):
    baseline, second = fitted
    classes = baseline.classes_
    if not np.array_equal(classes, second.classes_):
        raise ValueError("Mismatched labels")
    p = baseline.predict_proba(texts)
    q = second.decision_function(texts)
    if q.ndim == 1:
        q = np.c_[-q, q]
    q = np.exp(2 * (q - q.max(axis=1, keepdims=True)))
    q /= q.sum(axis=1, keepdims=True)
    pb, qb = p.argmax(axis=1), q.argmax(axis=1)
    combined = .5 * (p + q)
    rb = combined.argmax(axis=1)
    spans = evidence(second, texts, rb)
    ok = (rb == pb) & (rb == qb) & np.array([bool(x) for x in spans])
    j = np.arange(len(texts))
    return {
        "tfidf_logistic": (classes[pb], p[j, pb], np.ones(len(texts), bool)),
        "evidence_router": (classes[rb], combined[j, rb], ok),
    }, spans


def threshold(predicted, scores, eligible, y, floor):
    ranked = np.flatnonzero(eligible)
    ranked = ranked[np.argsort(-scores[ranked], kind="stable")]
    right = np.cumsum(predicted[ranked] == y[ranked])
    best = None
    for i, row in enumerate(ranked):
        n = i + 1
        if n >= MIN_N and right[i] / n >= floor and (
                n == len(ranked) or scores[ranked[n]] < scores[row]):
            best = float(scores[row])
    return best


def select(pred, cutoff):
    labels, scores, ok = pred
    return np.zeros(len(labels), bool) if cutoff is None else ok & (scores >= cutoff)


def wilson(k, n):
    if not n:
        return None
    p, z = k / n, 1.95996398454
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(center - radius), float(center + radius)]


def score(pred, mask, y):
    n = int(mask.sum())
    k = int((pred[0][mask] == y[mask]).sum())
    return {"accepted": n, "agreed": k, "coverage": n / len(y),
            "agreement": k / n if n else None, "agreement_wilson95": wilson(k, n)}


def day_ci(diff, days):
    by = defaultdict(lambda: [0, 0])
    for day, delta in zip(days, diff):
        by[day][0] += int(delta)
        by[day][1] += 1
    counts = np.array(list(by.values()))
    rng = np.random.default_rng(2026)
    sim = counts[rng.integers(0, len(counts), (2000, len(counts)))].sum(axis=1)
    return list(np.quantile(sim[:, 0] / sim[:, 1], [.025, .975]))


def run(path, out, review):
    (train, valid, test), dupes = load(path)
    fitted = models()

    def texts(rows):
        return [x["text"] for x in rows]

    def labels(rows):
        return np.array([x["issue"] for x in rows])

    for model in fitted:
        model.fit(texts(train), labels(train))
    pv, _ = predict(fitted, texts(valid))
    pt, _ = predict(fitted, texts(test))
    yv, yt = labels(valid), labels(test)
    result = {
        "product": "Credit card",
        "sample_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split_rows": {"train": len(train), "validation": len(valid), "test": len(test)},
        "split_dates": {"train": ["2025-01-01", "2025-06-30"],
                        "validation": ["2025-07-01", "2025-09-30"],
                        "test": ["2025-10-01", "2025-12-31"]},
        "duplicates_removed": dupes,
        "train_issue_count": len(fitted[0].classes_),
        "minimum_validation_acceptances": MIN_N,
        "target_agreement": TARGET,
        "target_coverage_uplift": UPLIFT,
        "operating_points": {},
    }
    for floor in (TARGET, .90, .85):
        block, accepted = {}, {}
        for k in pv:
            cutoff = threshold(*pv[k], yv, floor)
            v = select(pv[k], cutoff)
            accepted[k] = select(pt[k], cutoff)
            block[k] = {"threshold": cutoff, "validation": score(pv[k], v, yv),
                        "test": score(pt[k], accepted[k], yt)}
        diff = accepted["evidence_router"].astype(int) - accepted["tfidf_logistic"].astype(int)
        block.update(test_coverage_difference=float(diff.mean()),
                     test_coverage_diff_day_bootstrap95=day_ci(diff, [r["date"] for r in test]))
        if floor == TARGET:
            block["target_met"] = bool(all((block[k]["test"]["agreement"] or 0) >= floor for k in pv)
                                       and diff.mean() >= UPLIFT)
        result["operating_points"][str(floor)] = block
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if review:
        row = scrub(sys.stdin.read(8000))
        proposal, spans = predict(fitted, [row])
        r = proposal["evidence_router"]
        cutoff = result["operating_points"]["0.95"]["evidence_router"]["threshold"]
        cleared = result["operating_points"]["0.95"]["target_met"]
        accept = bool(cleared and select(r, cutoff)[0])
        print(json.dumps({"disposition": "propose" if accept else "manual_review",
                          "route": str(r[0][0]) if accept else None,
                          "evidence_offsets_in_scrubbed_text": spans[0] if accept else [],
                          "automated_write": False}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sample", type=Path)
    p.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--review-stdin", action="store_true")
    args = p.parse_args()
    run(args.sample, args.output, args.review_stdin)

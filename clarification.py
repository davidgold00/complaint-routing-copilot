"""Choose at most one neutral follow-up for close, explicitly covered route pairs."""
from itertools import combinations

PURCHASE = "Problem with a purchase shown on your statement"
PAYMENT = "Problem when making payments"
FEE = "Fees or interest"
REPORT = "Incorrect information on your report"
INVESTIGATION = "Problem with a company's investigation into an existing problem"
CLOSURE = "Closing your account"

# A small, auditable question bank. Not a model of what customers will answer.
QUESTIONS = (
    ("payment-or-charge", PAYMENT, PURCHASE,
     "Is the item a payment you made toward the card balance, or a purchase charged to the card?"),
    ("fee-or-charge", FEE, PURCHASE,
     "Is the item a fee or interest added by the card issuer, or a charge from a merchant?"),
    ("fee-or-payment", FEE, PAYMENT,
     "Is the main issue a fee or interest charge, or how a payment to the card balance was handled?"),
    ("report-or-charge", REPORT, PURCHASE,
     "Which record needs correcting first: the credit report or the card statement?"),
    ("report-or-payment", REPORT, PAYMENT,
     "Which record needs correcting first: the credit report or a payment posted to the card account?"),
    ("investigation-or-charge", INVESTIGATION, PURCHASE,
     "Is the requested next step to open a dispute about a purchase or to review a decision on a dispute already investigated?"),
    ("closure-or-fee", CLOSURE, FEE,
     "Is the requested resolution about closing or reopening the account, or correcting a fee or interest charge?"),
)

MAX_MARGIN = 0.18
MIN_PAIR_MASS = 0.45


def choose_question(ranked, *, already_clear=False):
    """Rank covered pairs by 2*min(p_a,p_b); raw ML scores are not calibrated."""
    if already_clear:
        return {"status": "not_suggested", "reason": "analyst_marked_issue_clear"}
    if len(ranked) < 2:
        return {"status": "not_suggested", "reason": "insufficient_candidates"}
    first, second = ranked[:2]
    scores = {r["route"]: r["model_score"] for r in ranked}
    if scores[first["route"]] - scores[second["route"]] > MAX_MARGIN:
        return {"status": "not_suggested", "reason": "one_route_leads"}
    # Never substitute a question about two lower-ranked routes merely because
    # the most plausible route has no matching question in the bank.
    pairs = {frozenset((a, b)): (qid, question)
             for qid, a, b, question in QUESTIONS}
    options = []
    for a, b in combinations(scores, 2):
        if first["route"] not in (a, b):
            continue
        pair = frozenset((a, b))
        if pair not in pairs or scores[a] + scores[b] < MIN_PAIR_MASS:
            continue
        if abs(scores[a] - scores[b]) > MAX_MARGIN:
            continue
        qid, prompt = pairs[pair]
        options.append((2 * min(scores[a], scores[b]), qid, prompt, [a, b]))
    if not options:
        return {"status": "not_suggested", "reason": "no_supported_close_pair"}
    _, qid, prompt, routes = sorted(options, key=lambda x: (-x[0], x[1]))[0]
    return {"status": "suggested_for_review", "question_id": qid, "question": prompt,
            "distinguishes": routes,
            "analyst_check": "Skip if the intake already answers this. If neither option fits, continue manual review."}

# One-question clarification trial

The existing model narrows the menu. The adaptive policy proposes a single
follow-up only if the leading route and a close alternative have a vetted
question in the bank. It prioritizes pairs with more weight on the weaker
route. The margins and combined-score floor are design settings, not calibrated
probabilities or proven thresholds. A reviewer can skip the question if the
narrative already answers it. The optional local text check is unchanged and
does not choose a question or a route.

## Check feasibility before the full trial

Use a separate pilot on the actual masked excerpts. Record how many qualify
for an adaptive prompt, how often that prompt has a usable answer in the
withheld text, and the static unresolved rate. If all improvement must come
from those follow-ups, even a perfect conversion cannot reach a 20% reduction
when the share of all pilot cases with usable adaptive answers is less than
one fifth of the static unresolved rate. This is a planning bound, not a
model result; prompt suppression and reviewer behavior can also change outcomes.

## How to test the decision

1. Freeze the question bank, gates, eligibility rules and analysis before
   opening adjudicated results. Use the frozen later CFPB period or a newer
   untouched period with compatible taxonomy. Sample both covered and
   unsupported pairs, clear intakes and cases with no retrievable answer;
   report the full-cohort result, plus coverage by route pair. If sampling
   disproportionately, report by stratum and use documented population weights
   for any population claim; the supplied scorer is unweighted.
2. Two reviewers independently read the full local narrative and mark all
   acceptable routes (or no supportable route). A third adjudicates differences.
   Do not show the recorded issue or any model ranking during gold review.
   Withhold only a real, discriminating passage from a reviewer-facing excerpt.
   Retain control cases with no usable answer; do not invent a customer reply.
3. Compare original static prompts against adaptive prompts. Give both reviewers
   the same excerpt, ranked routes and the option not to ask. Use different
   reviewers for the same case and counterbalance assignments. An answer custodian
   supplies a withheld passage only when it answers the question that reviewer
   actually chose to ask. Otherwise answer unavailable. Each reviewer gets at
   most one question, then selects one route or leaves the case unresolved.
   Mask policy names and turn the LLM off in both arms to isolate question
   selection; separately randomize LLM evidence on/off if testing its value.
4. Primary target: at least 20% fewer unresolved cases relative to the static
   benchmark, with no increase in questions asked or wrong routes and no drop
   in correct dispositions. Use paired uncertainty intervals and report
   actual counts, including correct abstentions and open cases where the independent
   review supports a route. These categories partition unresolved cases. The CLI returns point
   estimates only, not statistical evidence. This replay tests review with
   available evidence, not live reply rates, service time or savings.

Keep the trial under `.local/`. The scorer accepts one JSONL row per case
and arm, with keys `case` (opaque local key), `arm` (`static` or
`adaptive`), `asked` (boolean), `route` (selected route or null) and
`gold` (same independently adjudicated list in both arms; empty if none).
It reports counts only.

```sh
python clarification_eval.py .local/clarification-trial.jsonl
```

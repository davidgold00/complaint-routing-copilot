# Complaint Routing Copilot

**A complaint may mention a payment, a fee, and a disputed charge in the same paragraph. The intake decision is which team should see it first.**

Complaint Routing Copilot turns credit-card complaint text into a short, evidence-backed review card. A customer operations lead can estimate queue workload, and an intake analyst can inspect three likely routes instead of starting with a 15-label taxonomy. The analyst still owns the decision. The tool never opens a ticket, sends a complaint, or contacts a customer.

On 8,623 held-out complaints, the **three-label ML shortlist included the recorded issue in 88.5% of cases**, versus **54.2%** for always showing the three most common issues. That's a better place to start a human review, not permission to route automatically.

> **Release decision: assist review, don’t automate routing.** A stricter evidence gate did not beat the simpler classifier on coverage. The workbench instead gives reviewers a shortlist to inspect, with a separate test of whether the recorded issue appears in that list.

## What changed the decision

| Question | Test on 8,623 held-out CFPB complaints | Decision |
| --- | --- | --- |
| Can a high-confidence policy suggest one route at scale? | At the 95% label-agreement target, coverage fell from **19.1%** with TF-IDF logistic regression to **17.4%** with the two-model evidence gate. Both exceeded 95% agreement among accepted cases. | Keep single-route automation off. The stricter policy missed the +10 percentage point coverage goal. |
| Can ML narrow down the list an analyst reviews? | **7,628 of 8,623** recorded issues were in the ML top three versus **4,674** for the three most frequent training labels (**+34.3 pp**, paired day-bootstrap 95% interval: +32.9 to +35.7). | Use the shortlist as a review aid. This does not measure review time or specialist-routing accuracy. |
| Does a local language model add reliable evidence? | The original six-case test abstained on every real intake. A later, larger local model returned an exact evidence pointer on one fictional intake. Neither test measures accuracy or time saved. | Optional evidence check only. It cannot rank, add, or assign routes. |

For the single-route gate, the coverage difference was **−1.72 percentage points** (paired day-bootstrap 95% interval: −2.19 to −1.25). [Strict-gate results](results/benchmark.json) · [Shortlist results](results/shortlist.json) · [Local-model smoke test](results/local-review-smoke.json)

## Three tools, three different jobs

| How it helps | What runs | What comes out |
| --- | --- | --- |
| **Plan the queue** | Replay arithmetic from observed coverage and mismatches at the 95%, 90%, and 85% validation targets. | What fraction would and wouldn’t get a single-route suggestion if historical rates repeated. These are scenarios, not staffing or savings forecasts. |
| **Review an intake** | A model trained on earlier archived credit-card narratives ranks three labels. Model-supporting words give the analyst a place to look. | A ranked menu, a targeted clarification question, and a human decision. Very short or empty intakes return a clarification request. |
| **Check text evidence** | An opt-in local LLM sees only the scrubbed narrative and the model’s shortlisted labels. A strict check accepts only an allowed label and an exact, unique span. | A text pointer for inspection or an abstention. Exact quotation does not establish that the evidence supports the right route. |

## Try it without downloading complaint data

**Read a [saved review card](results/example-review.json).** The fictional intake mentions an unfamiliar merchant charge. The ML shortlist puts a disputed purchase first, followed by incorrect report information and fees or interest. The optional text check points to the mention of the unfamiliar charge. It does not choose among a duplicate charge, a merchant dispute, or an unrecognized purchase. The card asks that question and leaves the route unassigned.

**Inspect the queue plan.** From the repository root, Python 3.12 is enough. No model, packages, or network access required.

```sh
python planner.py --volume 1000
```

At historical test rates, the stricter policy would give roughly **174** single-route suggestions per 1,000 complaints versus **191** for the simpler one. Both counts are hypothetical. All 1,000 cases still go to human review.

## Research extension: ask a question only when it could help

The [adaptive clarification experiment](https://github.com/davidgold00/complaint-routing-copilot/pull/1) compares a static question with a single targeted question when two plausible routes are close and a vetted question exists. On the same 8,623 archived complaints, the adaptive policy suggested a question for **295 (3.4%)**, versus 8,623 under the static prompt policy. In 1,271 cases there was no supported close pair; in 7,057 one route led.

This measures question suggestions, not questions an analyst actually asked, customer responses, resolved cases, or better routing. The workbench on this branch is unchanged. The draft includes a [feasibility check and independent reviewer trial design](https://github.com/davidgold00/complaint-routing-copilot/blob/12031499716d89f16f608c7d61a75bca34d217ed/CLARIFICATION_TRIAL.md) for testing whether fewer cases remain unresolved without more wrong routes. [Aggregate audit](https://github.com/davidgold00/complaint-routing-copilot/blob/12031499716d89f16f608c7d61a75bca34d217ed/results/clarification-audit.json)

## Generate a review card locally

**Run the trained classifier on a fictional intake.** Complete the [archive setup](#data-limits-and-reproduction) below, then run:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python workbench.py fit .local/credit-card-2025.csv
printf '%s' 'I found a charge from a merchant I do not recognize, and the bank did not resolve my dispute.' | python workbench.py review
```

Without `--ai`, this command prints the shortlist and clarification question. Review does not save the intake or open a ticket. Add `--ai` for an optional second look with a compatible loopback chat-completions server. The shipped adapter targets `127.0.0.1:18085` and returns offsets, not raw quotes. Only load a model cache generated by the local `fit` command.

For optional local inference, start a compatible server in a separate terminal. For example:

```sh
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 18085 --alias local-qwen
```

Then add `--ai` to the same review command. If the server is off, the model does not return exact evidence, or the evidence is ambiguous, the card remains a manual review. No cloud key is needed and the planner and ML shortlist do not depend on an LLM.

## Data, limits, and reproduction

The benchmark uses **34,002 unique records** drawn from the [CFPB historical narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/), split into January–June training, July–September validation, and October–December 2025 test. The current CFPB bulk download does not contain narratives. The labels are issues consumers selected, not independently verified routing outcomes. This is one product, one historical year, and an opt-in archive. The shortlist is an exploratory audit on the same holdout, not an independent replication.

For a human trial, compare the 15-label menu with the three-candidate card on counterbalanced cases, with an independently adjudicated route. Measure analyst time and correct routes. Keep the LLM only if adding it to that same card improves one without worsening the other. No trial or savings estimate is claimed.

Use Python 3.12. Archive downloads are about 415 MiB. Files and model caches stay in `.local/`; no complaint text or per-complaint IDs are published.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
umask 077
mkdir -p .local
(cd .local && xargs -n 1 curl -fLO < ../archive-urls.txt && sha256sum -c ../archive-sha256.txt)
python build_sample.py .local/CCDB_Export_*.zip
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python benchmark.py .local/credit-card-2025.csv
python -m unittest -v
```

[Evaluation protocol](PROTOCOL.md) · [Local reviewer](local_review.py)

# Complaint Routing Copilot

**Which credit-card complaints can get a suggested specialist route, and which still need people to triage them?** A wrong route wastes reviewer time. This project measures how much manual triage a selective text model might handle without mistaking confidence for correctness.

## Result: keep human triage as the default

On **8,623** real held-out complaints from October–December 2025, both policies passed the 95% point-agreement target among cases they selected. The added evidence gate **reduced**, rather than increased, coverage.

| Policy at the 95% validation target | Suggested cases | Coverage of held-out cases | Agreement with recorded labels |
| --- | ---: | ---: | ---: |
| Word and character TF-IDF + logistic regression | 1,646 | 19.1% | 95.4% |
| Two-model agreement + evidence check | 1,498 | 17.4% | 95.9% |

The difference was **−1.72 percentage points** of coverage (paired day-bootstrap 95% interval: −2.19 to −1.25 pp), missing the prespecified **+10 pp** goal. At a separately reported 90% validation threshold, the evidence policy covered 2.53 pp more, but the achieved agreement was only 91.3%. That's a different tradeoff, not a pass. [Aggregate results](results/benchmark.json).

The benchmark used 34,002 unique records across train, validation, and test. Labels reflect the consumer's reported issue, not an independently verified specialist route. The intervals describe this archive replay, not a production queue. The next step is to independently label a sample and measure review accuracy and time before automating any routing.

## How the workflow works

1. **Read the narrative locally.** Remove direct email/URL patterns, digits, and redaction markers before fitting. This is a limited scrubber, not a guarantee of anonymity; don't export individual records.
2. **Score and compare routes.** A word/character text classifier provides the baseline. The evidence policy checks agreement with a second classifier and points the reviewer to specific supporting words.
3. **Abstain when needed.** Thresholds come from earlier dates. Unless the release gate is met, replay remains manual-first. Neither path writes to an actual ticketing system.
4. **Optional local model.** A separate reviewer accepts proposed route labels, asks a local LLM for a route and exact evidence, and returns character offsets or abstains. It is not part of the held-out benchmark and does not override it. It is a review prototype, not proof of reviewer value.

## Run from the archive

Use Python 3.12. [CFPB’s historical narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) contains the original archived records; the live structured bulk file does not contain the narrative column.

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

The download is roughly 420 MiB. Only aggregate metrics are published. Use a current, controlled copy of the archive for model experiments and keep local copies untracked. [Protocol and limits](PROTOCOL.md).

To try the optional offline reviewer, run a compatible local chat-completions server on loopback only, without exposing the server to the network. The example uses `llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 18085 --alias local-qwen`. Pipe one JSON object with a fictional `narrative` and an array of candidate `routes` to `python local_review.py`. The response contains status, an allowed route if any, and zero-based offsets into the input rather than the text. A literal string check is not a semantic review; inspect any suggestion before acting. The [six-case local model smoke test](results/local-review-smoke.json) sent all six archive cases to manual review. It confirms the conservative fallback runs, not that the LLM improves routing. Reproduce the smoke test with `python smoke_local_model.py .local/credit-card-2025.csv` while the local server is running.

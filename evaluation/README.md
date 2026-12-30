# Statistical RAG evaluation

This benchmark complements the two focused service tests with a quantitative,
reproducible experiment. It calls the actual `RagService.ask` and `JsonVectorStore`
using a temporary index. It never changes the application's existing index.

## Dataset

`benchmark.json` v1.0.0 contains 16 fictional document pages and 39 hand-authored
queries: 27 answerable (including direct, paraphrased and multi-page questions)
and 12 unanswerable (8 near-domain distractors and 4 out-of-domain questions).
Each answerable question has an explicit set of relevant document/page IDs.
Unanswerable questions have no relevant pages. Page text is already extracted:
this experiment does not test PDF parsing, OCR or chunking.

## Run from the repository root

Install Python 3.12+ and the development dependencies:

```bash
python -m pip install -e ".[dev]"
python -m ragsource.evaluation
```

The default bag-of-words baseline needs neither a model download nor an API key.
It tests the real retrieval/threshold code, not the quality of the production
semantic model. To evaluate the production default embedding model (requires an
initial download, then can reuse the local model cache):

```bash
python -m ragsource.evaluation --embedder fastembed --output evaluation/fastembed.json
```

Both modes use the extractive generator, never Gemini. They compare k=1, 3, 5
at threshold 0.20, then k=5 at thresholds 0.40 and 0.60. The k=5, threshold=0.20
configuration corresponds to the application's default settings. Embedding
scores are model-dependent, so equal thresholds do not imply equal calibration.

The CLI prints a compact comparison and writes a JSON report with all metrics,
per-category summaries, confusion counts, page rankings, similarity scores,
and per-question measurements. Compare configurations on the same case IDs.
Inspect false accepts, false refusals and incomplete multi-page retrieval rather
than selecting a winner based on a single number. Run `pytest` to check the
metric implementations and exercise the offline benchmark.

## Metrics and uncertainty

| Metric | Definition |
| --- | --- |
| Precision@k | Number of unique relevant pages in the returned top k divided by k; missing slots count as misses. |
| Recall@k | Relevant pages retrieved divided by total labeled relevant pages. |
| Hit@k | At least one labeled page returned. |
| Complete retrieval | All labeled pages returned. |
| MRR | Mean reciprocal rank of the first relevant page (zero if none). |
| nDCG@k | Discounted binary relevance normalized by the ideal ranking. |
| Decision accuracy | (TP + TN) / n, using the API grounded flag as the acceptance decision. |
| Answerable acceptance | TP / (TP + FN); does not imply a correct answer. |
| Unanswerable refusal | TN / (TN + FP); near-domain negatives are particularly important. |
| Acceptance precision | TP / (TP + FP). |
| Citation validity | Distinct [S<number>] markers in each answer that resolve to returned sources, divided by all such markers. |
| Citation relevance | Distinct markers resolving to a labeled relevant page divided by all such markers. |
| Latency | Median and nearest-rank P95 of individual service calls, including query embedding but excluding index construction. |

Ranking metrics are macro-averaged across answerable questions only, including
zeros for refused questions. A metric with an empty denominator is JSON null.
For binary rates, the report shows counts, the point estimate and a nominal 95%
Wilson score interval. Macro-averaged ranking scores use a seeded case bootstrap
(2,000 resamples) and percentile intervals. Citation fractions are descriptive.
These intervals illustrate uncertainty conditional on the small synthetic
benchmark, not population-level guarantees: cases share documents and are not
independent random samples. Do not interpret overlapping intervals as a formal
paired significance test. Latency is exploratory and hardware/cache/order
dependent, not a production SLA.

## Observed offline baseline

The [first CI benchmark run](https://github.com/engdareenbassamesleem/ragsource/actions/runs/52712286865)
completed successfully on 30 December 2026 (16 tests passed). The logged
rounded results are:

| k | Threshold | Recall@k | MRR | Unanswerable refusal | Decision accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.20 | 85.2% | 0.963 | 33.3% | 79.5% |
| 3 | 0.20 | 100.0% | 0.981 | 33.3% | 79.5% |
| 5 | 0.20 | 100.0% | 0.981 | 33.3% | 79.5% |
| 5 | 0.40 | 74.1% | 0.815 | 41.7% | 71.8% |
| 5 | 0.60 | 16.7% | 0.185 | 91.7% | 41.0% |

At the default threshold, all 27 answerable queries were accepted, but only
4 of 12 unanswerable queries were refused (8 false accepts). Increasing the
threshold to 0.60 improved refusal (11/12) while sharply reducing retrieval
recall. This is the expected coverage/rejection trade-off. Perfect recall on
this small dataset does not imply perfect precision or answer correctness.
These are observed lexical-baseline results, **not** FastEmbed or Gemini scores.
The full JSON report is available from the run's artifact while retained by
GitHub.

## Limitations and next experiment

- Labels measure page relevance, not claim-level entailment, factual correctness,
  answer completeness or hallucination. The extractive fallback naturally emits
  syntactically valid source markers; validity is not evidence of accuracy.
- `grounded` means at least one passage cleared the similarity threshold, not
  that the answer is supported. Near-domain negatives can therefore be accepted
  incorrectly.
- This English-only synthetic benchmark has one chunk per page, no real scanned
  PDFs, no adversarial instructions and no external human annotation. Do not
  advertise its scores as production accuracy.
- Configuration comparisons are exploratory; tuning on these questions and
  reporting the same questions as held-out test performance would be leakage.

Next, create a separate frozen test set from authorized real PDF documents,
with page labels verified by two reviewers and disagreements adjudicated.
Use a distinct development set for threshold tuning, then run the semantic
model and optionally Gemini on the held-out set. Human-grade answer correctness,
claim support and citation entailment, and report the annotator agreement and
paired performance changes. Keep all generated outputs and configurations.

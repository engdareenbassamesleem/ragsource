"""Reproducible retrieval and abstention evaluation on a labeled synthetic corpus."""

import argparse
import json
import math
import random
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

from ragsource.embeddings import FastEmbedder
from ragsource.llm import ExtractiveGenerator
from ragsource.models import Chunk
from ragsource.service import RagService
from ragsource.store import JsonVectorStore

CONFIGS = ((1, 0.20), (3, 0.20), (5, 0.20), (5, 0.40), (5, 0.60))
STOPWORDS = set("a an the is are do does can of to for in on at and what when how which".split())


def tokens(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


class LexicalEmbedder:
    """Offline bag-of-words baseline; vocabulary is fitted on documents only."""

    def __init__(self, documents):
        self.vocabulary = sorted({word for text in documents for word in tokens(text)})

    def encode(self, texts):
        vectors = []
        for text in texts:
            counts = Counter(tokens(text))
            vectors.append([float(counts[word]) for word in self.vocabulary])
        return vectors


def page_key(source):
    return f"{source.document_id}:{source.page}"


def ranking_metrics(relevant, retrieved, k):
    """Page-level binary relevance; missing result slots count as misses in P@k."""
    if not relevant:
        return {}
    seen = set()
    gains = []
    for page in retrieved[:k]:
        gains.append(int(page in relevant and page not in seen))
        seen.add(page)
    hits = sum(gains)
    dcg = sum(gain / math.log2(i + 2) for i, gain in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "precision_at_k": hits / k,
        "recall_at_k": hits / len(relevant),
        "hit_at_k": int(hits > 0),
        "complete_retrieval": int(hits == len(relevant)),
        "reciprocal_rank": next((1 / (i + 1) for i, gain in enumerate(gains) if gain), 0.0),
        "ndcg_at_k": dcg / ideal,
    }


def wilson(successes, n):
    """Nominal 95% Wilson interval for a binary rate."""
    if not n:
        return None
    p = successes / n
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return {
        "successes": successes,
        "n": n,
        "estimate": p,
        "ci95_wilson": [max(0.0, center - half), min(1.0, center + half)],
    }


def bootstrap_mean(values, seed=42, iterations=2000):
    """Case-resampled percentile interval (conditional on this benchmark)."""
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.mean(rng.choices(values, k=n)) for _ in range(iterations))
    return {
        "n": n,
        "estimate": statistics.mean(values),
        "ci95_bootstrap": [means[int(0.025 * iterations)], means[int(0.975 * iterations) - 1]],
    }


def citation_metrics(answer, sources, relevant):
    markers = set(re.findall(r"\[(S\d+)\]", answer))
    by_marker = {source.citation: page_key(source) for source in sources}
    valid = markers & by_marker.keys()
    return {
        "citation_markers": len(markers),
        "valid_markers": len(valid),
        "relevant_markers": sum(by_marker[marker] in relevant for marker in valid),
        "has_citation": bool(markers),
    }


def summarize(rows):
    positive = [row for row in rows if row["answerable"]]
    negative = [row for row in rows if not row["answerable"]]
    accepted = [row for row in rows if row["accepted"]]
    tp = sum(row["accepted"] for row in positive)
    fp = sum(row["accepted"] for row in negative)
    tn = len(negative) - fp
    fn = len(positive) - tp
    markers = sum(row["citation_markers"] for row in rows)
    valid = sum(row["valid_markers"] for row in rows)
    relevant = sum(row["relevant_markers"] for row in rows)
    times = sorted(row["latency_ms"] for row in rows)
    return {
        "n": len(rows),
        "answerable_n": len(positive),
        "unanswerable_n": len(negative),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "decision_accuracy": wilson(tp + tn, len(rows)),
        "answerable_acceptance": wilson(tp, len(positive)),
        "unanswerable_refusal": wilson(tn, len(negative)),
        "acceptance_precision": wilson(tp, tp + fp),
        "ranking_answerable_only": {
            "precision_at_k": bootstrap_mean([r["precision_at_k"] for r in positive]),
            "recall_at_k": bootstrap_mean([r["recall_at_k"] for r in positive]),
            "hit_at_k": wilson(sum(r["hit_at_k"] for r in positive), len(positive)),
            "complete_retrieval": wilson(
                sum(r["complete_retrieval"] for r in positive), len(positive)
            ),
            "mrr": bootstrap_mean([r["reciprocal_rank"] for r in positive]),
            "ndcg_at_k": bootstrap_mean([r["ndcg_at_k"] for r in positive]),
        },
        "citations": {
            "marker_count": markers,
            "valid_marker_count": valid,
            "relevant_marker_count": relevant,
            "valid_marker_fraction": valid / markers if markers else None,
            "relevant_marker_fraction": relevant / markers if markers else None,
            "accepted_with_citation": wilson(
                sum(r["has_citation"] for r in accepted), len(accepted)
            ),
        },
        "latency_ms": {
            "median": statistics.median(times) if times else None,
            "p95_nearest_rank": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        },
    }


def validate_dataset(data):
    keys = [f"{p['document_id']}:{p['page']}" for p in data["pages"]]
    ids = [case["id"] for case in data["cases"]]
    if not keys or not ids or len(keys) != len(set(keys)) or len(ids) != len(set(ids)):
        raise ValueError("Benchmark requires nonempty, unique page and case IDs")
    for case in data["cases"]:
        labels = case["relevant_pages"]
        if len(labels) != len(set(labels)) or not set(labels).issubset(keys):
            raise ValueError(f"Invalid relevance labels in {case['id']}")


def evaluate(data, embedder, configs=CONFIGS):
    validate_dataset(data)
    pages = data["pages"]
    embeddings = embedder.encode([page["text"] for page in pages])
    chunks = [
        Chunk(id=f"{p['document_id']}:{p['page']}", embedding=vector, **p)
        for p, vector in zip(pages, embeddings, strict=True)
    ]
    results = []
    with tempfile.TemporaryDirectory() as directory:
        store = JsonVectorStore(Path(directory) / "index.json")
        for document_id in sorted({chunk.document_id for chunk in chunks}):
            store.replace_document(document_id, [c for c in chunks if c.document_id == document_id])
        generator = ExtractiveGenerator()
        for k, threshold in configs:
            service = RagService(store, embedder, generator, minimum_score=threshold)
            rows = []
            for case in data["cases"]:
                relevant = set(case["relevant_pages"])
                started = perf_counter()
                result = service.ask(case["question"], top_k=k)
                elapsed = (perf_counter() - started) * 1000
                retrieved = [page_key(source) for source in result.sources]
                rows.append(
                    {
                        "id": case["id"],
                        "question": case["question"],
                        "category": case["category"],
                        "answerable": bool(relevant),
                        "accepted": result.grounded,
                        "relevant_pages": sorted(relevant),
                        "retrieved_pages": retrieved,
                        "source_scores": [source.score for source in result.sources],
                        "latency_ms": elapsed,
                        **ranking_metrics(relevant, retrieved, k),
                        **citation_metrics(result.answer, result.sources, relevant),
                    }
                )
            categories = sorted({row["category"] for row in rows})
            results.append(
                {
                    "top_k": k,
                    "minimum_score": threshold,
                    "summary": summarize(rows),
                    "by_category": {
                        category: summarize([r for r in rows if r["category"] == category])
                        for category in categories
                    },
                    "cases": rows,
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/benchmark.json"))
    parser.add_argument("--embedder", choices=["lexical", "fastembed"], default="lexical")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--output", type=Path, default=Path("evaluation/report.json"))
    args = parser.parse_args()
    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    validate_dataset(data)
    embedder = (
        LexicalEmbedder([page["text"] for page in data["pages"]])
        if args.embedder == "lexical"
        else FastEmbedder(args.model)
    )
    report = {
        "benchmark_version": data["version"],
        "embedder": args.embedder,
        "model": args.model if args.embedder == "fastembed" else "document_bag_of_words",
        "generator": "extractive",
        "corpus_pages": len(data["pages"]),
        "benchmark_cases": len(data["cases"]),
        "configurations": evaluate(data, embedder),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("k  threshold  recall    MRR       refusal   decision accuracy")
    for item in report["configurations"]:
        summary = item["summary"]
        ranking = summary["ranking_answerable_only"]
        print(
            f"{item['top_k']:<2} {item['minimum_score']:<10.2f} "
            f"{ranking['recall_at_k']['estimate']:<9.3f} "
            f"{ranking['mrr']['estimate']:<9.3f} "
            f"{summary['unanswerable_refusal']['estimate']:<9.3f} "
            f"{summary['decision_accuracy']['estimate']:.3f}"
        )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()

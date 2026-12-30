import json
from pathlib import Path

import pytest

from ragsource.evaluation import (
    LexicalEmbedder,
    bootstrap_mean,
    citation_metrics,
    evaluate,
    ranking_metrics,
    wilson,
)
from ragsource.models import Source


def test_ranking_metrics_known_ranks():
    result = ranking_metrics({"a:1", "a:2"}, ["b:1", "a:1", "a:1"], 3)
    assert result["precision_at_k"] == pytest.approx(1 / 3)
    assert result["recall_at_k"] == 0.5
    assert result["reciprocal_rank"] == 0.5
    assert result["hit_at_k"] == 1
    assert result["complete_retrieval"] == 0
    assert 0 < result["ndcg_at_k"] < 1
    assert ranking_metrics({"a:1"}, [], 3)["recall_at_k"] == 0
    assert ranking_metrics(set(), ["a:1"], 3) == {}


def test_intervals():
    result = wilson(0, 10)
    assert result["estimate"] == 0
    assert result["ci95_wilson"][0] == pytest.approx(0)
    assert result["ci95_wilson"][1] == pytest.approx(0.27753, abs=1e-5)
    assert wilson(0, 0) is None
    assert bootstrap_mean([1, 1])["ci95_bootstrap"] == [1, 1]
    assert bootstrap_mean([]) is None


def test_citation_validity_is_not_relevance():
    source = Source(
        citation="S1",
        document_id="a",
        filename="a.pdf",
        page=1,
        score=0.8,
        excerpt="Evidence",
    )
    actual = citation_metrics("See [S1] and [S9]. Again [S1].", [source], {"b:2"})
    assert actual["citation_markers"] == 2
    assert actual["valid_markers"] == 1
    assert actual["relevant_markers"] == 0


def test_benchmark_runs_offline():
    path = Path(__file__).resolve().parents[1] / "evaluation" / "benchmark.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    embedder = LexicalEmbedder([p["text"] for p in data["pages"]])
    results = evaluate(data, embedder, configs=((3, 0.2),))
    summary = results[0]["summary"]
    assert summary["n"] == len(data["cases"]) == 39
    assert summary["answerable_n"] == 27
    assert summary["unanswerable_n"] == 12
    assert sum(summary["confusion_matrix"].values()) == summary["n"]
    assert len(results[0]["cases"]) == summary["n"]
    assert 0 <= summary["ranking_answerable_only"]["mrr"]["estimate"] <= 1
    assert summary["citations"]["valid_marker_fraction"] == 1

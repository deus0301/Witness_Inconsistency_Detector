"""Cross-cluster candidate pairs (pipeline/disagreement.py)."""
from __future__ import annotations

import numpy as np

from pipeline.disagreement import cross_cluster_pairs
from tests.conftest import make_claim


def _unit(*rows):
    m = np.array(rows, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_pairs_cross_clusters_only_and_respect_similarity():
    # claims 0,1 in cluster 0; claim 2 in cluster 1 close to claim 0; claim 3 unclustered, far away
    emb = _unit([1, 0, 0], [1, 0.1, 0], [0.95, 0.3, 0], [0, 0, 1])
    labels = np.array([0, 0, 1, -1])
    claims = [make_claim(i, f"c{i}", account=f"acct{i}") for i in range(4)]
    pairs = cross_cluster_pairs(emb, labels, claims, k=1, min_similarity=0.5)
    assert (0, 1) not in pairs                      # same cluster: already scored
    assert (0, 2) in pairs or (1, 2) in pairs        # nearest claim across the boundary
    assert all(3 not in p for p in pairs)            # below the similarity cut-off


def test_unclustered_claims_get_neighbours_and_same_account_is_skipped():
    emb = _unit([1, 0], [0.99, 0.1], [0.98, 0.2])
    labels = np.array([0, -1, -1])
    claims = [make_claim(0, "a", account="A"), make_claim(1, "b", account="B"), make_claim(2, "c", account="A")]
    pairs = cross_cluster_pairs(emb, labels, claims, k=2, min_similarity=0.0)
    assert (0, 1) in pairs and (1, 2) in pairs
    assert (0, 2) not in pairs                      # both from account A


def test_pipeline_finds_conflict_between_separate_clusters(cfg, monkeypatch):
    import pipeline.run as run_module
    from clustering.embed import MockEmbedder
    from nli_scoring.scorer import MockNLIScorer
    from pipeline.report import render_markdown
    from pipeline.run import run_pipeline

    claims = [make_claim(0, "The getaway car was a red car", account="A"),
              make_claim(1, "The getaway car was not a red car", account="B")]
    # the clustering puts the two conflicting claims in different clusters
    monkeypatch.setattr(run_module, "cluster_from_config", lambda emb, cfg, algo=None: np.array([0, 1]))
    cfg["disagreement"]["contradiction_threshold"] = 0.8              # mock scores 0.85
    cfg["checks"]["enabled"] = False

    cfg["candidates"]["cross_cluster_k"] = 0
    alone = run_pipeline(claims, cfg, MockEmbedder(), MockNLIScorer(), verbose=False)
    assert alone.report["summary"]["n_pairs_scored"] == 0

    cfg["candidates"]["cross_cluster_k"] = 3
    cfg["candidates"]["cross_cluster_min_similarity"] = 0.0
    res = run_pipeline(claims, cfg, MockEmbedder(), MockNLIScorer(), verbose=False)
    assert res.n_in_cluster == 0 and res.report["summary"]["n_cross_cluster_pairs"] == 1
    assert res.report["summary"]["n_cross_cluster_conflicts"] == 1
    disputed = res.report["findings"]["disputed"]
    assert len(disputed) == 1 and "across topics" in disputed[0]["topic"]
    assert "Conflicts across clusters" in render_markdown(res.report)


def test_k_zero_and_max_pairs():
    emb = _unit([1, 0], [0.9, 0.1], [0.8, 0.3], [0.7, 0.5])
    labels = np.array([0, 1, 2, 3])
    claims = [make_claim(i, f"c{i}") for i in range(4)]
    assert cross_cluster_pairs(emb, labels, claims, k=0, min_similarity=0.0) == []
    capped = cross_cluster_pairs(emb, labels, claims, k=3, min_similarity=0.0, max_pairs=2)
    assert len(capped) == 2 and (0, 1) in capped    # the most similar pairs are kept

"""Tests for run_discovery_cycle — split out of orchestrate.py's old
monolithic run_ingestion_cycle (2026-11-08, "every part of this
machine should always be working"). See orchestrate.run_discovery_cycle's
own docstring for the full reasoning: discovery (mining/clustering/
visual_clustering/anomaly_detection/performance_tiers) is pure local
CPU work on whatever's ALREADY annotated and now runs on its OWN
schedule, independent of annotation's multi-hour-to-multi-day backlog
drain time, instead of sitting idle behind one shared lock/sequential
call.

These tests mirror the exact per-niche isolation assertions that used
to live in test_orchestrate.py (as part of run_ingestion_cycle), just
targeting run_discovery_cycle directly — no annotation-stage mocking
needed since this cycle no longer touches poll/download/annotation/
classification at all.
"""
from unittest.mock import patch

from qualume.orchestrate import run_discovery_cycle


def test_run_discovery_cycle_calls_mining_pass_niche_scoped():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass") as mock_mining, \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_mining.return_value = {
            "tested": 5, "proposed_or_refreshed": 2,
            "skipped_not_significant": 3, "retired": 0, "errors": [],
        }

        result = run_discovery_cycle()

    assert result["mining"]["niches_processed"] == 1
    assert result["mining"]["by_niche"]["fitness/workout content"] == mock_mining.return_value
    mock_mining.assert_called_once_with(applies_to_workflow_type="tiktok_reels", niche="fitness/workout content")


def test_run_discovery_cycle_isolates_a_whole_mining_stage_failure():
    """A mining-pass failure (e.g. a transient DB hiccup across the
    whole stage) must not be fatal to the cycle's result — same
    whole-stage isolation discipline as every other stage. NICHE-SCOPED
    shape: isolation happens PER NICHE inside mining['by_niche'], not
    as a single top-level mining['error']."""
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass") as mock_mining, \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_mining.side_effect = RuntimeError("simulated mining failure")

        result = run_discovery_cycle()

    assert result["mining"]["by_niche"]["fitness/workout content"]["error"] is not None
    assert "simulated mining failure" in result["mining"]["by_niche"]["fitness/workout content"]["error"]


def test_run_discovery_cycle_calls_cluster_pass_niche_scoped():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass") as mock_cluster, \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_cluster.return_value = {
            "embedding": {"succeeded": 3, "failed": 0},
            "clustering": {"n_total": 70, "proposed": 1, "retired": 0},
        }

        result = run_discovery_cycle()

    assert result["clustering"]["by_niche"]["fitness/workout content"] == mock_cluster.return_value
    mock_cluster.assert_called_once_with(applies_to_workflow_type="tiktok_reels", niche="fitness/workout content")


def test_run_discovery_cycle_isolates_a_whole_clustering_stage_failure():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass") as mock_cluster, \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_cluster.side_effect = RuntimeError("simulated Voyage outage")

        result = run_discovery_cycle()

    assert result["clustering"]["by_niche"]["fitness/workout content"]["error"] is not None
    assert "simulated Voyage outage" in result["clustering"]["by_niche"]["fitness/workout content"]["error"]


def test_run_discovery_cycle_calls_visual_cluster_pass_niche_scoped():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass") as mock_visual_cluster, \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_visual_cluster.return_value = {
            "embedding": {"succeeded": 2, "failed": 0, "skipped_no_video": 0},
            "clustering": {"n_total": 50, "proposed": 1, "retired": 0},
        }

        result = run_discovery_cycle()

    assert result["visual_clustering"]["by_niche"]["fitness/workout content"] == mock_visual_cluster.return_value
    mock_visual_cluster.assert_called_once_with(
        applies_to_workflow_type="tiktok_reels", niche="fitness/workout content"
    )


def test_run_discovery_cycle_isolates_a_whole_visual_clustering_stage_failure():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass") as mock_visual_cluster, \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_visual_cluster.side_effect = RuntimeError("simulated Voyage multimodal outage")

        result = run_discovery_cycle()

    assert result["visual_clustering"]["by_niche"]["fitness/workout content"]["error"] is not None
    assert "simulated Voyage multimodal outage" in result["visual_clustering"]["by_niche"]["fitness/workout content"]["error"]


def test_run_discovery_cycle_calls_anomaly_detection_niche_scoped():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies") as mock_anomaly, \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_anomaly.return_value = {
            "status": "ok", "n_items": 50, "viral_outliers": [], "underperformer_outliers": [],
        }

        result = run_discovery_cycle()

    assert result["anomaly_detection"]["by_niche"]["fitness/workout content"] == mock_anomaly.return_value
    mock_anomaly.assert_called_once_with(niche="fitness/workout content")


def test_run_discovery_cycle_isolates_a_whole_anomaly_detection_stage_failure():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies") as mock_anomaly, \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        mock_anomaly.side_effect = RuntimeError("simulated IsolationForest failure")

        result = run_discovery_cycle()

    assert result["anomaly_detection"]["by_niche"]["fitness/workout content"]["error"] is not None
    assert "simulated IsolationForest failure" in result["anomaly_detection"]["by_niche"]["fitness/workout content"]["error"]


def test_run_discovery_cycle_calls_performance_tiers_niche_scoped():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers") as mock_tiers:

        mock_tiers.return_value = {"status": "ok", "n_clusters": 3, "tiers": []}

        result = run_discovery_cycle()

    assert result["performance_tiers"]["by_niche"]["fitness/workout content"] == mock_tiers.return_value
    mock_tiers.assert_called_once_with(niche="fitness/workout content")


def test_run_discovery_cycle_isolates_a_whole_performance_tiers_stage_failure():
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={}), \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers") as mock_tiers:

        mock_tiers.side_effect = RuntimeError("simulated KMeans failure")

        result = run_discovery_cycle()

    assert result["performance_tiers"]["by_niche"]["fitness/workout content"]["error"] is not None
    assert "simulated KMeans failure" in result["performance_tiers"]["by_niche"]["fitness/workout content"]["error"]


def test_run_discovery_cycle_processes_multiple_real_niches_independently():
    """Real multi-niche shape: with 2+ real niches present, each gets
    its OWN scoped call — one niche's result/failure must not affect
    another's."""
    with patch("qualume.orchestrate.list_distinct_niches",
               return_value=["fitness/workout content", "food/cooking/recipe content"]), \
         patch("qualume.orchestrate.run_mining_pass") as mock_mining, \
         patch("qualume.orchestrate.run_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={}):

        def mining_side_effect(applies_to_workflow_type, niche):
            if niche == "fitness/workout content":
                raise RuntimeError("fitness mining failed")
            return {"tested": 3, "proposed_or_refreshed": 1}
        mock_mining.side_effect = mining_side_effect

        result = run_discovery_cycle()

    assert result["mining"]["niches_processed"] == 2
    assert "error" in result["mining"]["by_niche"]["fitness/workout content"]
    assert result["mining"]["by_niche"]["food/cooking/recipe content"] == {
        "tested": 3, "proposed_or_refreshed": 1,
    }


def test_run_discovery_cycle_runs_all_five_stages_independently():
    """Real proof this cycle has NO dependency on annotation/
    classification stage functions at all anymore — only list_distinct_niches
    plus the five discovery functions need patching, nothing from
    orchestrate's annotation side."""
    with patch("qualume.orchestrate.list_distinct_niches", return_value=["fitness/workout content"]), \
         patch("qualume.orchestrate.run_mining_pass", return_value={"tested": 1}), \
         patch("qualume.orchestrate.run_cluster_pass", return_value={"n_total": 1}), \
         patch("qualume.orchestrate.run_visual_cluster_pass", return_value={"n_total": 1}), \
         patch("qualume.orchestrate.detect_anomalies", return_value={"status": "ok"}), \
         patch("qualume.orchestrate.compute_performance_tiers", return_value={"status": "ok"}):

        result = run_discovery_cycle()

    assert set(result.keys()) == {
        "mining", "clustering", "visual_clustering", "anomaly_detection", "performance_tiers",
    }

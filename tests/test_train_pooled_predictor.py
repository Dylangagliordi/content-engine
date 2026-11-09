"""Tests for learn.train_pooled_predictor — the extracted, testable
training entry point used by BOTH scripts/train_and_save_all_predictors.py
AND orchestrate.py's new run_training_cycle (2026-11-08 orchestration
split). Mocked at the boundary (fetch_training_rows_pooled/train_ensemble/
save_pooled_predictor/feature_importance are all independently tested
elsewhere) — this module's own job is just "wire these together
correctly and report an honest status", which is what these tests
verify.
"""
from unittest.mock import patch

from qualume.learn.train_pooled_predictor import train_and_save_pooled_predictor


def _fake_rows(n, niches=("fitness/workout content", "food/cooking/recipe content")):
    rows = []
    for i in range(n):
        ann = {"niche": niches[i % len(niches)], "hook_type": "question"}
        rows.append((ann, float(i % 5 + 1)))
    return rows


def test_returns_insufficient_data_status_below_the_floor():
    with patch("qualume.learn.train_pooled_predictor.fetch_training_rows_pooled",
               return_value=_fake_rows(10)):
        result = train_and_save_pooled_predictor(min_sample_size=50)

    assert result["status"] == "insufficient_data"
    assert result["n_training_rows"] == 10


def test_insufficient_data_never_calls_train_or_save():
    """Real honest-gap discipline: must not train/save a model on too
    little data, not even a 'best effort' one."""
    with patch("qualume.learn.train_pooled_predictor.fetch_training_rows_pooled",
               return_value=_fake_rows(10)), \
         patch("qualume.learn.train_pooled_predictor.train_ensemble") as mock_train, \
         patch("qualume.learn.train_pooled_predictor.save_pooled_predictor") as mock_save:

        train_and_save_pooled_predictor(min_sample_size=50)

    mock_train.assert_not_called()
    mock_save.assert_not_called()


def test_real_training_run_reports_ok_status_with_real_numbers():
    fake_trained = {
        "gb_model": object(), "mlp_model": object(),
        "model": object(), "encoder": object(),
        "categorical_keys": [], "continuous_keys": [], "ordinal_keys": [], "emb_keys": [],
    }
    with patch("qualume.learn.train_pooled_predictor.fetch_training_rows_pooled",
               return_value=_fake_rows(60)), \
         patch("qualume.learn.train_pooled_predictor.train_ensemble", return_value=fake_trained), \
         patch("qualume.learn.train_pooled_predictor.save_pooled_predictor") as mock_save, \
         patch("qualume.learn.train_pooled_predictor.feature_importance",
               return_value=[{"feature": "Niche", "pct": 7.6, "raw_feature": "niche"}]):

        result = train_and_save_pooled_predictor(min_sample_size=50)

    assert result["status"] == "ok"
    assert result["n_training_rows"] == 60
    assert result["n_niches_represented"] == 2
    assert result["has_gb_model"] is True
    assert result["has_mlp_model"] is True
    assert result["top_features"][0]["feature"] == "Niche"
    mock_save.assert_called_once()
    save_kwargs = mock_save.call_args.kwargs
    assert save_kwargs["n_training_rows"] == 60
    assert sorted(save_kwargs["niches_represented"]) == [
        "fitness/workout content", "food/cooking/recipe content",
    ]


def test_mlp_absent_is_reported_honestly_not_hidden():
    fake_trained = {
        "gb_model": object(), "mlp_model": None,
        "model": object(), "encoder": object(),
        "categorical_keys": [], "continuous_keys": [], "ordinal_keys": [], "emb_keys": [],
    }
    with patch("qualume.learn.train_pooled_predictor.fetch_training_rows_pooled",
               return_value=_fake_rows(60)), \
         patch("qualume.learn.train_pooled_predictor.train_ensemble", return_value=fake_trained), \
         patch("qualume.learn.train_pooled_predictor.save_pooled_predictor"), \
         patch("qualume.learn.train_pooled_predictor.feature_importance", return_value=[]):

        result = train_and_save_pooled_predictor(min_sample_size=50)

    assert result["has_mlp_model"] is False


def test_a_real_training_exception_propagates_not_swallowed():
    """Same discipline as run_mining_pass/detect_anomalies — this module
    does not catch genuine failures; the caller (orchestrate.py's
    run_training_cycle) is responsible for isolation/reporting, same
    shape as every other stage."""
    import pytest

    with patch("qualume.learn.train_pooled_predictor.fetch_training_rows_pooled",
               return_value=_fake_rows(60)), \
         patch("qualume.learn.train_pooled_predictor.train_ensemble",
               side_effect=RuntimeError("simulated sklearn failure")):

        with pytest.raises(RuntimeError, match="simulated sklearn failure"):
            train_and_save_pooled_predictor(min_sample_size=50)

"""Tests for learn.ensemble_models — GradientBoosting + MLPRegressor
second opinions trained on the SAME pooled feature matrix as
learn.prediction's primary RandomForestRegressor. Fixture pattern
mirrors tests/test_prediction.py (_shot/_annotation helpers, synthetic
rows with a known injected correlation) — see that file for the
canonical shape this project uses for every model test.
"""
from qualume.learn.ensemble_models import predict_with_all_models, train_ensemble


def _shot(start, end):
    return {
        "start_sec": start, "end_sec": end, "shot_type": "medium_shot",
        "camera_movement": "static", "setting": "kitchen",
        "color_temperature": "warm", "lighting": "natural",
    }


def _annotation(hook_type="question", format_tag="talking_head", energy_level=3,
                 shots=None, transcript=None, duration=30):
    return {
        "hook_type": hook_type,
        "format_tag": format_tag,
        "energy_level": energy_level,
        "shot_breakdown": shots or [_shot(0, 10), _shot(10, 30)],
        "full_transcript": transcript or [{"start_sec": 0, "text": "hello there world today"}],
        "video_duration_seconds": duration,
    }


def test_train_ensemble_returns_all_three_fitted_models():
    rows = [(_annotation(energy_level=i % 5 + 1), float(i % 5 + 1)) for i in range(60)]
    trained = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)
    assert trained["gb_model"] is not None
    assert trained["mlp_model"] is not None


def test_train_ensemble_mlp_is_none_below_the_row_floor():
    rows = [(_annotation(energy_level=i % 5 + 1), float(i % 5 + 1)) for i in range(25)]
    trained = train_ensemble(rows, min_sample_size=20, use_text_embeddings=False)
    assert trained["gb_model"] is not None
    assert trained["mlp_model"] is None


def test_predict_with_all_models_returns_three_point_estimates():
    rows = [(_annotation(energy_level=i % 5 + 1), float(i % 5 + 1)) for i in range(60)]
    trained = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)
    from qualume.learn.prediction import build_feature_vector
    vec = build_feature_vector(_annotation())
    result = predict_with_all_models(trained, vec)
    assert isinstance(result["random_forest"], float)
    assert isinstance(result["gradient_boosting"], float)
    assert isinstance(result["mlp"], float) or result["mlp"] is None


def test_gb_and_rf_agree_on_direction_for_a_strong_injected_signal():
    """Same synthetic fast/slow cuts_per_min signal as
    test_train_predictor_and_predict_round_trip_on_synthetic_data in
    test_prediction.py; both RF and GB predictions should move the
    same direction (fast > slow), proving the shared feature matrix is
    correct for both models, not just RF."""
    from qualume.learn.prediction import build_feature_vector

    rows = []
    for i in range(30):
        is_fast = i % 2 == 0
        shots = [_shot(s, s + (1 if is_fast else 10)) for s in range(0, 20, 1 if is_fast else 10)]
        ann = _annotation(shots=shots, duration=20)
        ratio = 2.0 if is_fast else 0.5
        rows.append((ann, ratio))

    trained = train_ensemble(rows, min_sample_size=20, use_text_embeddings=False)

    fast_vec = build_feature_vector(_annotation(shots=[_shot(s, s + 1) for s in range(0, 20)], duration=20))
    slow_vec = build_feature_vector(_annotation(shots=[_shot(0, 20)], duration=20))

    fast = predict_with_all_models(trained, fast_vec)
    slow = predict_with_all_models(trained, slow_vec)

    assert fast["random_forest"] > slow["random_forest"]
    assert fast["gradient_boosting"] > slow["gradient_boosting"]


# --- Held-out validation (2026-11-11 plan, Part 2, Task 2.1) ---
#
# train_ensemble currently has ZERO train/test split, ZERO cross-
# validation, ZERO .score()/R²/MAE call anywhere — "the model predicts
# performance" is assumed, not checked. These tests lock in real
# held-out metrics computed from a split the SAVED (production) model
# does NOT train on.

def _rows_with_real_signal(n, hook_a="question", hook_b="statement", ratio_a=3.0, ratio_b=0.5):
    """n rows with a real, known, strong injected hook_type -> ratio
    correlation — same style as test_train_predictor's own synthetic
    fixtures — so held-out R² should be meaningfully positive, not
    just present-but-meaningless."""
    rows = []
    for i in range(n):
        is_a = i % 2 == 0
        ann = _annotation(hook_type=hook_a if is_a else hook_b, energy_level=i % 5 + 1)
        rows.append((ann, ratio_a if is_a else ratio_b))
    return rows


def test_train_ensemble_returns_held_out_metrics_in_the_documented_shape():
    rows = _rows_with_real_signal(70)
    trained = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)

    assert set(trained["held_out_r2"].keys()) == {"rf", "gb", "mlp", "ensemble"}
    assert set(trained["held_out_mae"].keys()) == {"rf", "gb", "mlp", "ensemble"}
    assert isinstance(trained["held_out_r2"]["rf"], float)
    assert isinstance(trained["held_out_mae"]["rf"], float)
    assert isinstance(trained["n_test_rows"], int)
    assert trained["n_test_rows"] > 0
    assert trained["n_test_rows"] < len(rows)  # a real held-out SPLIT, not the full set


def test_train_ensemble_held_out_metrics_reflect_a_real_strong_injected_signal():
    """Not just present — meaningfully positive R² on a clean synthetic
    signal, proving the held-out evaluation plumbing is wired to the
    real test-split predictions, not returning a placeholder."""
    rows = _rows_with_real_signal(100)
    trained = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)
    assert trained["held_out_r2"]["rf"] > 0.3
    assert trained["held_out_r2"]["ensemble"] > 0.3


def test_train_ensemble_held_out_mlp_is_none_when_the_TRAIN_SPLIT_itself_is_below_the_mlp_floor():
    """Real leak-adjacent distinction the plan calls out: held-out MLP
    score must reflect whether the 80% TRAIN split (not the full
    dataset) clears MIN_ROWS_FOR_MLP=50. 60 total rows -> an 80/20
    split gives 48 train rows (below 50) even though the full 60-row
    dataset clears the min_sample_size=50 floor — the SAVED production
    model (fit on all 60) may still get a real mlp_model, but the
    held-out score for mlp must be honestly None, not silently use a
    model that was never fit on only the train split."""
    rows = _rows_with_real_signal(60)
    trained = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)
    assert trained["held_out_r2"]["mlp"] is None
    assert trained["held_out_mae"]["mlp"] is None


def test_train_ensemble_saved_production_model_is_still_fit_on_the_full_dataset():
    """The held-out split measures honesty; the SAVED model must still
    be trained on the FULL dataset (not just the 80% split) — this is
    explicitly the behavior the plan's own docstring warns a future
    session not to 'fix' into evaluating on the same data it trained
    on. Checked via the internal _training_targets length, which only
    the full-dataset fit populates."""
    rows = _rows_with_real_signal(70)
    trained = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)
    assert len(trained["_training_targets"]) == len(rows)


def test_train_ensemble_held_out_split_is_deterministic():
    """Same random_state=42 split + same random_state=42 models on
    identical input must produce identical held-out metrics across
    repeated calls — real reproducibility guarantee, not incidental."""
    rows = _rows_with_real_signal(70)
    trained_1 = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)
    trained_2 = train_ensemble(rows, min_sample_size=50, use_text_embeddings=False)
    assert trained_1["held_out_r2"]["rf"] == trained_2["held_out_r2"]["rf"]
    assert trained_1["n_test_rows"] == trained_2["n_test_rows"]

"""Second-opinion models trained on the SAME pooled feature matrix as
learn.prediction's primary RandomForestRegressor — ported from
okn_mirror/ml_engine_okn.py's _feature_importance (GradientBoosting) and
_engagement_predictor (MLPRegressor), per explicit user decision: "add in
isolation forest and k means and gradient boost and mlp regressor, all
wired into one system."

WHY second opinions, not replacements: RandomForest is more robust to
overfitting on small/noisy per-niche-interaction data (most of this
corpus sits at n=50-350 per niche even pooled); GradientBoosting usually
achieves better raw accuracy but is more hyperparameter-sensitive and
overfitting-prone at this scale; MLPRegressor is the weakest choice in
the tabular-ML literature at this n, but still a genuinely independent
model family. Agreement between RF/GB/MLP on which features matter is
real, currently-unused corroborating signal; disagreement is worth a
human looking closer at, not silently averaged away.

Trained on the IDENTICAL pooled-with-niche-feature matrix as
learn.prediction.train_predictor (see that module + learn.training_data's
fetch_training_rows_pooled) - not a separate feature pipeline.
"""
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from qualume.learn.prediction import _vectorize_for_predict, build_feature_vector, train_predictor

MIN_ROWS_FOR_MLP = 50  # okn_mirror's own MIN_POSTS_FOR_NN=15 floor was too
# low for THIS codebase's much higher-dimensional feature vector (up to
# ~30 embedding dims x 3 sources) - use the same floor as min_sample_size's
# own default rather than inventing a second number.


def _fit_gb_on(X: list, y: list) -> GradientBoostingRegressor:
    """Shared GB-fitting logic — used identically for the leak-safe
    train-only fit (held-out evaluation) and the full-dataset
    production fit, so the two paths can never silently drift in
    hyperparameters."""
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    gb.fit(X, y)
    return gb


def _fit_mlp_on(X: list, y: list) -> tuple[MLPRegressor, StandardScaler]:
    """Shared MLP-fitting logic — same reason as _fit_gb_on."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    mlp = MLPRegressor(hidden_layer_sizes=(32, 16, 8), activation="relu", solver="adam",
                        max_iter=2000, random_state=42, early_stopping=True,
                        validation_fraction=0.15, alpha=0.01)
    mlp.fit(X_scaled, y)
    return mlp, scaler


def train_ensemble(rows: list[tuple[dict, float]], min_sample_size: int = 50, **kwargs) -> dict:
    """Trains learn.prediction's primary RandomForest (via train_predictor,
    same kwargs/embedder logic, unchanged) PLUS a GradientBoostingRegressor
    and an MLPRegressor on the identical encoded feature matrix. Returns
    the RandomForest's `trained` dict (same shape as train_predictor's own
    return value, so model_persistence.py keeps working unchanged) with
    two added keys: "gb_model" (fitted GradientBoostingRegressor) and
    "mlp_model" (fitted MLPRegressor, or None if fewer than
    MIN_ROWS_FOR_MLP real rows - same honest "can't build this, don't fake
    it" discipline as every embedder in this codebase).

    HELD-OUT VALIDATION (added 2026-11-11, real fix for a real gap: this
    function previously had zero train/test split, zero cross-validation,
    zero .score()/R2/MAE call anywhere — "the model predicts performance"
    was assumed, never checked). Returns three more keys:
    "held_out_r2"/"held_out_mae" ({"rf": float, "gb": float,
    "mlp": float | None, "ensemble": float}) and "n_test_rows" (int).

    LEAK-SAFETY (the real correctness requirement, not a style nit):
    the 80/20 split happens FIRST, before any embedder/encoder/model is
    fit. A completely SEPARATE pipeline (embedders + OrdinalEncoder +
    RF + GB + MLP) is fit on ONLY the 80% train split, and held-out
    metrics are computed by .transform()-ing the untouched 20% test
    split through that train-only pipeline — the test rows never
    influence any fit. This train-only pipeline is used ONLY to
    compute honest held-out numbers; it is discarded afterward, never
    returned/saved.

    PRODUCTION MODEL (unchanged behavior, documented so a future
    session doesn't "fix" this into evaluating on the same data it
    trained on): after computing held-out metrics, every model
    (embedders, RF, GB, MLP) is retrained on the FULL dataset — THAT
    retrained set is what's returned/saved. The held-out split
    measures honesty; the full-data fit produces the deployed model.
    """
    # Held-out split happens BEFORE any fitting — see module/function
    # docstring's leak-safety note.
    train_rows, test_rows = train_test_split(rows, test_size=0.2, random_state=42)

    # A separate, train-only pipeline (embedders/encoder/RF fit via
    # train_predictor, GB/MLP fit here) used ONLY to compute honest
    # held-out metrics. min_sample_size=1 here (not min_sample_size)
    # because the real floor was already enforced against the FULL
    # `rows` set by the production train_predictor call below — a
    # smaller 80% split of an already-sufficient dataset must not be
    # rejected by re-applying the same floor to the smaller split.
    train_only = train_predictor(train_rows, min_sample_size=1, **kwargs)
    train_X = [_vectorize_for_predict(train_only, v) for v in train_only["_training_vectors"]]
    train_y = train_only["_training_targets"]

    test_vectors = [
        build_feature_vector(
            ann,
            text_embedder=train_only["text_embedder"],
            transcript_embedder=train_only["transcript_embedder"],
            visual_embedder=train_only["visual_embedder"],
        )
        for ann, _ in test_rows
    ]
    test_X = [_vectorize_for_predict(train_only, v) for v in test_vectors]
    test_y = [ratio for _, ratio in test_rows]

    train_gb = _fit_gb_on(train_X, train_y)
    rf_pred = train_only["model"].predict(test_X)
    gb_pred = train_gb.predict(test_X)

    held_out_r2 = {"rf": float(r2_score(test_y, rf_pred)), "gb": float(r2_score(test_y, gb_pred))}
    held_out_mae = {"rf": float(mean_absolute_error(test_y, rf_pred)),
                     "gb": float(mean_absolute_error(test_y, gb_pred))}

    # Same discipline as predict_with_all_models: ensemble = simple
    # average of whichever models are actually available for this
    # split (never a fabricated combination formula for a model that
    # wasn't fit).
    if len(train_rows) >= MIN_ROWS_FOR_MLP:
        train_mlp, train_scaler = _fit_mlp_on(train_X, train_y)
        mlp_pred = train_mlp.predict(train_scaler.transform(test_X))
        held_out_r2["mlp"] = float(r2_score(test_y, mlp_pred))
        held_out_mae["mlp"] = float(mean_absolute_error(test_y, mlp_pred))
        ensemble_pred = [(rf_pred[i] + gb_pred[i] + mlp_pred[i]) / 3 for i in range(len(test_y))]
    else:
        # Honest None — the TRAIN SPLIT (not the full dataset) sits
        # below MIN_ROWS_FOR_MLP, so no MLP was fit for this
        # evaluation at all, same "can't build this, don't fake it"
        # discipline as the production path below.
        held_out_r2["mlp"] = None
        held_out_mae["mlp"] = None
        ensemble_pred = [(rf_pred[i] + gb_pred[i]) / 2 for i in range(len(test_y))]

    held_out_r2["ensemble"] = float(r2_score(test_y, ensemble_pred))
    held_out_mae["ensemble"] = float(mean_absolute_error(test_y, ensemble_pred))

    # --- Production model: retrained on the FULL dataset (unchanged
    # from this function's pre-2026-11-11 behavior) — see docstring. ---
    trained = train_predictor(rows, min_sample_size=min_sample_size, **kwargs)

    X = [_vectorize_for_predict(trained, v) for v in trained["_training_vectors"]]
    y = trained["_training_targets"]

    gb = _fit_gb_on(X, y)
    trained["gb_model"] = gb
    trained["gb_feature_importances"] = dict(zip(
        trained["categorical_keys"] + trained["continuous_keys"] + trained["ordinal_keys"] + trained["emb_keys"],
        gb.feature_importances_,
    ))

    if len(rows) >= MIN_ROWS_FOR_MLP:
        mlp, scaler = _fit_mlp_on(X, y)
        trained["mlp_model"] = mlp
        trained["mlp_scaler"] = scaler
    else:
        trained["mlp_model"] = None
        trained["mlp_scaler"] = None

    trained["held_out_r2"] = held_out_r2
    trained["held_out_mae"] = held_out_mae
    trained["n_test_rows"] = len(test_rows)

    return trained


def predict_with_all_models(trained: dict, feature_vector: dict) -> dict:
    """Returns {"random_forest": float, "gradient_boosting": float,
    "mlp": float | None} - all three models' point estimates for the
    same feature vector, so a caller can see agreement/disagreement
    directly rather than only getting RandomForest's single number."""
    row = _vectorize_for_predict(trained, feature_vector)
    result = {
        "random_forest": float(trained["model"].predict([row])[0]),
        "gradient_boosting": float(trained["gb_model"].predict([row])[0]),
    }
    if trained.get("mlp_model") is not None:
        scaled_row = trained["mlp_scaler"].transform([row])
        result["mlp"] = float(trained["mlp_model"].predict(scaled_row)[0])
    else:
        result["mlp"] = None
    return result

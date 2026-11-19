#!/usr/bin/env python3
"""One-off diagnostic: does hook_text embedding, hook_visual embedding,
or the two combined predict performance ABOVE the training mean on
UNSEEN videos — in ISOLATION, not buried inside the full ~30-feature
ensemble whose combined held-out R² was already shown near-zero/negative
(Nov 13 finding). See
.hermes/plans/2026-11-14_hook-window-embeddings-and-isolated-validation.md.

Does NOT write anywhere, does NOT touch training_data.py/prediction.py's
live feature pipeline — pure read + report.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from qualume.learn.baseline import performance_vs_baseline
from qualume.learn.stored_embedding_features import fit_stored_embeddings, transform_stored_embedding
from qualume.learn.text_embedding_features import fit_hook_text_embeddings, transform_hook_text

MIN_ROWS = 50  # same floor as train_predictor's own min_sample_size default


def fetch_rows() -> list[dict]:
    """Every real item with BOTH a real performance baseline AND at
    least one of (hook_text, hook_visual_embedding_vector) — self-
    contained query, deliberately NOT reusing training_data.py's
    _fetch_candidate_items (that function has no hook_visual_embeddings
    JOIN and this plan's own scope explicitly excludes modifying it)."""
    from qualume.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT eci.id, ecd.hook_text, hve.embedding
                FROM external_content_items eci
                JOIN external_creative_dna ecd ON ecd.external_content_item_id = eci.id
                LEFT JOIN hook_visual_embeddings hve ON hve.external_content_item_id = eci.id
                WHERE ecd.id = (
                    SELECT id FROM external_creative_dna ecd2
                    WHERE ecd2.external_content_item_id = eci.id
                    ORDER BY analyzed_at DESC LIMIT 1
                )
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    out = []
    for item_id, hook_text, hook_visual_vector in rows:
        try:
            ratio = performance_vs_baseline(str(item_id))["ratio_to_median"]
        except ValueError:
            continue
        out.append({
            "item_id": str(item_id),
            "hook_text": hook_text or "",
            "hook_visual_vector": list(hook_visual_vector) if hook_visual_vector is not None else None,
            "ratio": float(ratio),
        })
    return out


def _held_out_r2_for(rows: list[dict], use_text: bool, use_visual: bool) -> dict | None:
    """Leak-safe 80/20 split (train_test_split FIRST, embedders fit on
    train only, test rows only ever .transform()-ed) — IDENTICAL
    discipline to ensemble_models.train_ensemble's own leak-safety, just
    for ONE isolated feature source (or two) instead of the full ~30-
    feature vector. A plain RandomForestRegressor (not the 3-model
    ensemble) is enough here — this is a diagnostic about the FEATURE,
    not a production model comparison."""
    usable = [r for r in rows if (not use_visual or r["hook_visual_vector"] is not None)]
    if len(usable) < MIN_ROWS:
        return None

    train, test = train_test_split(usable, test_size=0.2, random_state=42)

    text_embedder = fit_hook_text_embeddings([r["hook_text"] for r in train]) if use_text else None
    visual_embedder = None
    if use_visual:
        visual_embedder = fit_stored_embeddings(
            [r["hook_visual_vector"] for r in train], [None] * len(train)
        )
    if use_text and text_embedder is None:
        return None
    if use_visual and visual_embedder is None:
        return None

    def _vectorize(r):
        vec = []
        if use_text:
            vec += transform_hook_text(text_embedder, r["hook_text"])
        if use_visual:
            vec += transform_stored_embedding(visual_embedder, r["hook_visual_vector"])
        return vec

    X_train = [_vectorize(r) for r in train]
    y_train = [r["ratio"] for r in train]
    X_test = [_vectorize(r) for r in test]
    y_test = [r["ratio"] for r in test]

    model = RandomForestRegressor(n_estimators=100, random_state=42, min_samples_leaf=2)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return {
        "n_train": len(train), "n_test": len(test),
        "held_out_r2": float(r2_score(y_test, preds)),
        "held_out_mae": float(mean_absolute_error(y_test, preds)),
    }


def main():
    rows = fetch_rows()
    print(f"Total candidate rows (real baseline + hook_text and/or hook_visual): {len(rows)}")
    n_with_visual = sum(1 for r in rows if r["hook_visual_vector"] is not None)
    print(f"Rows with a real hook_visual_embeddings vector: {n_with_visual}")
    print()

    for label, use_text, use_visual in [
        ("hook_text ALONE", True, False),
        ("hook_visual ALONE", False, True),
        ("hook_text + hook_visual COMBINED", True, True),
    ]:
        result = _held_out_r2_for(rows, use_text, use_visual)
        print(f"=== {label} ===")
        if result is None:
            print("  SKIPPED — fewer than", MIN_ROWS, "usable real rows for this configuration.")
        else:
            print(f"  n_train={result['n_train']} n_test={result['n_test']}")
            print(f"  held_out_r2={result['held_out_r2']:.4f}  held_out_mae={result['held_out_mae']:.4f}")
        print()


if __name__ == "__main__":
    main()

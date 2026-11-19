QUALUME — FULL SYSTEM DATA-FLOW AUDIT (2026-11-11)
Built by reading every src/qualume/*.py module directly (not inferred).

LEGEND
  [AUTO]   = runs unattended on an n8n schedule, hits server.py
  [MANUAL] = exists, works, but only runs if a human types the command
  [DEAD]   = written, tested, never called by anything live
  $        = costs real money per call (Gemini/Claude/Voyage)
  ML       = an actual machine-learning model (not just stats/rules)


┌══════════════════════════════════════════════════════════════════════╗
║  LOOP A — ANNOTATION CYCLE  [AUTO, n8n every 20 min]                  ║
║  POST /run-annotation-cycle → orchestrate.run_annotation_cycle()     ║
╚══════════════════════════════════════════════════════════════════════╝

  [1] POLL           poll_tiktok_watchlist.run_poll_cycle()
                      walks watched_accounts, yt-dlp fetch new video IDs
                      ⏸ PAUSED since 2026-11-01 (QUALUME_PAUSE_INGESTION=true,
                        baked into the LaunchAgent plist — confirmed live)
         │
         ▼
  [2] DOWNLOAD        tiktok_reader.download_pending_videos() / meta_ads_reader
                      ⏸ ALSO PAUSED (same flag gates both poll + download)
         │
         ▼           ═══ 21,885 videos sit downloaded, waiting here ═══
  [3] ANNOTATE $      gemini_watcher.annotate_and_store()
                      Gemini WATCHES the video, writes structured DNA:
                      hook_text, shot_breakdown, presenters, setting,
                      emotion_timeline, script_structure_timeline...
                      concurrency=4, ~$0.0046/video
                      → writes external_creative_dna
         │            ═══ only 3,792 of 21,885 have cleared this gate (17%) ═══
         ▼
  [4] CLASSIFY $      copy_classifier.classify_and_store_external()
                      Claude reads the copy, tags 22 boolean sales-technique
                      flags (scarcity, social proof, etc.) derived from a
                      technique_sequence → derive_booleans_from_sequence()
                      concurrency=4
         │
         ▼
  [5] CONTENT-TYPE $  content_type_classifier.classify_and_store_content_type()
                      Claude: is this SELLING or ORGANIC content?
                      (meta_ads items skip this — seeded free at ingest)


┌══════════════════════════════════════════════════════════════════════╗
║  LOOP B — DISCOVERY CYCLE  [AUTO, n8n every 7 min]                   ║
║  POST /run-discovery-cycle → orchestrate.run_discovery_cycle()      ║
║  Everything below runs ONCE PER NICHE (58 niches, looped, isolated) ║
╚══════════════════════════════════════════════════════════════════════╝

  [6] MINING (stats, not ML)     run_mining_pass.run_mining_pass()
      ├─ mining.mine_categorical_feature()      — every DNA column
      ├─ copy_mining.mine_boolean_copy_feature() — every one of 22 sales flags
      ├─ array_mining.mine_array_value() +
      │  mine_nested_field_value()               — nested/array DNA fields
      ├─ ALL tested against baseline.performance_vs_baseline()
      │  (video's views ÷ ITS OWN ACCOUNT's median — account-relative,
      │   computed fresh via SQL percentile_cont, never cached)
      └─ multiple_comparison.benjamini_hochberg()  — FDR correction, decides
         which raw p-values survive as real findings
         → validation.upsert_external_insight()  writes insights_external
         (12 real insights produced to date)

      ⚠ [DEAD CODE] replication.check_segment_replication() exists,
        is fully written, is NEVER called by run_mining_pass or anything
        else live. The hold-out replication check the project's own plans
        describe ("pattern must hold on a held-out split") does not run.

         │ (embeddings feed clustering below — same per-niche loop)
         ▼
  [7] EMBED — transcript (free)   transcript_embedding.embed_and_store()
                                   Voyage text embed, $0 (200M tok/mo free tier)
                                   runs INSIDE run_cluster_pass automatically

  [7b] EMBED — visual ($, OPT-IN) visual_embedding.embed_and_store()
                                   Voyage multimodal, $0.60/B pixels
                                   ⛔ NOT in the auto loop anymore (shipped
                                   2026-11-11) — only runs via manual
                                   scripts/backfill_visual_embeddings.py
         │
         ▼
  [8] CLUSTER (ML — HDBSCAN, unsupervised, UNWEIGHTED by performance)
      ├─ transcript_clustering.cluster_transcripts()
      │     HDBSCAN on RAW transcript embeddings (performance-blind)
      │     → Mann-Whitney U test AFTER, cluster vs. everything else
      │     → 25 real insights produced to date
      └─ visual_clustering.cluster_visual()
            same shape, on visual embeddings (whatever's been backfilled)
            → 4 real insights produced to date  ← weakest channel
      Both: LLM (Claude, cheap tier) reads 10 real transcripts/shots from
      each significant cluster, proposes a plain-English label
      ← THIS is the exact stage Part 1 of the plan improves (make the
        HDBSCAN input performance-aware via supervised UMAP, instead of
        clustering blind then testing after)
         │
         ▼
  [9] ANOMALY DETECTION (ML — IsolationForest, niche-scoped)
      anomaly_detection.detect_anomalies()
      flags individual videos way above/below niche-peer norms
         │
         ▼
  [10] PERFORMANCE TIERS (ML — KMeans forced k=2-3, niche-scoped)
      performance_tiers.compute_performance_tiers()
      buckets every video top/avg/low vs. niche peers


┌══════════════════════════════════════════════════════════════════════╗
║  LOOP C — TRAINING CYCLE  [AUTO, n8n every 4 hours]                  ║
║  POST /run-training-cycle → orchestrate.run_training_cycle()        ║
╚══════════════════════════════════════════════════════════════════════╝

  [11] FETCH POOLED ROWS  training_data.fetch_training_rows_pooled(niches=None)
                           pulls (annotation_dict, performance_ratio) across
                           ALL 58 niches, niche kept as ONE categorical feature
         │
         ▼
  [12] BUILD FEATURES      prediction.build_feature_vector()
       text_embedding_features (hook_text, PCA'd)       — 45.9% of signal
       features.engineered_features (structured, free)  — 34.7% of signal
       stored_embedding_features (visual embed, PCA'd)  — 13.0% of signal
       transcript embed, PCA'd                          —  6.4% of signal
         │
         ▼
  [13] TRAIN ENSEMBLE (ML — RandomForest + GradientBoosting + MLP)
       ensemble_models.train_ensemble()
       ⚠ CONFIRMED (grep, zero matches): NO train/test split, NO
       cross-validation, NO r2_score/.score() call anywhere in this
       function. Trains on 100% of 2,926 rows, saves immediately.
       "Accurate" is currently an ASSUMED claim, not a measured one.
       ← THIS is exactly what Part 2 of the plan fixes.
         │
         ▼
  [14] SAVE MODEL          model_persistence.save_pooled_predictor()
                           → data/models/pooled_predictor.joblib (+ .meta.json
                             with trained_at/n_rows/niches — NO accuracy field)
       (8 stale per-niche .joblib files also sit in data/models/ — leftover
        from an earlier per-niche architecture, superseded by pooled,
        never cleaned up — dead weight on disk, not dead code)


┌══════════════════════════════════════════════════════════════════════╗
║  THE PART NOBODY SCHEDULED — CONTENT GENERATION  [MANUAL CLI ONLY]   ║
║  scripts/... → run_batch.run_batch()  — NOT in server.py, NOT in     ║
║  orchestrate.py, NOT wired to ANY n8n workflow, NOT in any plist.   ║
╚══════════════════════════════════════════════════════════════════════╝

  THIS is the only place the trained model from Loop C actually gets USED
  to inform new content — and a human has to remember to run it by hand.

  [15] WRITE (LangGraph graph, write_ig_static.build_graph())
       load_playbook → ideate_angles($) → generate_variants($)
       → self_critique($, cheap rubric check)
       → [loop: regenerate_failed($) → self_critique] until pass/budget
       → finalize (drops exhausted failures)
         │
         ▼
  [16] EVAL GATE (deterministic, not ML)
       eval.harness.run_constraint_checks() — must_include/must_avoid
       checks against a golden set; REJECTS variants that fail (hard gate)
         │
         ▼
  [17] DESIGN (LangGraph graph, design_ig_static.run())
       select_template → place_headline_and_body → brand_consistency_check
       → render_png
         │
         ▼
  [18] SCORE — THE MODEL'S ONLY REAL CONSUMER
       run_batch.score_variant_if_model_available()
       → model_persistence.load_pooled_predictor()
       → prediction.predict_performance_for_annotation()
       Writes predicted_score to content_items — OBSERVATIONAL ONLY,
       does NOT gate publishing, a human weighs it. NULL if no model.
         │
         ▼
  [19] PERSIST            insert_content_item() → Postgres content_items


┌══════════════════════════════════════════════════════════════════════╗
║  SIDE SYSTEMS — NOT PART OF THE LIVE LOOP AT ALL                     ║
╚══════════════════════════════════════════════════════════════════════╝

  [DEAD/PARALLEL] okn_mirror/* — a full line-for-line PORT of a third-party
  analytics tool (okn-analytics), including its OWN embedding + ML engine
  (ml_engine_okn.py) and its OWN loader that reads Qualume's real Postgres
  data into okn's schema. Only ever invoked by two manual comparison
  scripts (scripts/run_okn_mirror.py, scripts/compare_okn_vs_qualume.py).
  Several of Qualume's OWN modules (ensemble_models, performance_tiers,
  anomaly_detection) have code comments citing okn_mirror as the pattern
  they ported FROM, but confirmed zero live import — okn_mirror is a
  reference/benchmark sitting in the repo, not a pipeline stage.

  [MANUAL] eval/compare_retry_benefit.py — one-off cost/benefit analysis
  script for whether the self_critique retry loop (step 15) is worth its
  extra API calls. Not scheduled, run by hand when asked.

  [DEAD] learn/replication.py — see note under step [6].


═══════════════════════════════════════════════════════════════════════
REAL NUMBERS (pulled live, 2026-11-11)
═══════════════════════════════════════════════════════════════════════
  Videos downloaded:        21,885
  Videos annotated:          3,792  (17% coverage — the real bottleneck)
  Niches tracked:                58
  Niches ≥40 annotated (clustering floor): ~8 of 58
  Insights produced to date: 41 total (25 transcript / 12 mining / 4 visual)
  Pooled model training rows: 2,926 across 58 niches
  Pooled model held-out accuracy: UNKNOWN — never measured
  n8n workflows active:           0 of 4 (all deactivated as of this session)


═══════════════════════════════════════════════════════════════════════
REAL CLOGS IDENTIFIED (ranked by expected impact)
═══════════════════════════════════════════════════════════════════════
  A. Annotation coverage (17%) gates almost everything downstream —
     clustering/mining/training all starve for data regardless of how
     good the algorithms are. Poll+download are PAUSED, so the backlog
     won't even grow, but 18K already-downloaded videos sit unannotated.
  B. Clustering (step 8) sorts blind to performance, tests after —
     the weakest channel (visual, 4 insights) is most exposed to this.
  C. The trained model (step 13) has NEVER been accuracy-checked —
     nobody actually knows if its predicted_score (step 18) means
     anything.
  D. THE BIGGEST STRUCTURAL GAP: steps 15-19 (the entire content-
     generation + scoring pipeline — the actual "use what we learned to
     make new content" payoff) is 100% manual, wired to NOTHING
     automated. All the discovery/training work in Loops A-C runs
     unattended every few minutes to 4 hours; the one piece that turns
     insight into action requires a human to remember to run a script.
  E. 8 stale per-niche model files + a full parallel okn_mirror port +
     an orphaned replication.py sit in the repo as dead weight/dead code
     — not harmful, but worth a cleanup pass separately from this plan.

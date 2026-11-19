"""One-off script: run the pooled cross-niche mining pass against the
real annotated dataset and print the honest result (survivors + niche
breakdown + pairs), per
.hermes/plans/2026-11-14_pooled-cross-niche-mining.md's "Done when"
criteria. Does NOT write to insights_external or touch any live cycle —
report-only, matching the plan's explicit scope.
"""
import json
import time

from qualume.learn.pooled_mining import run_pooled_mining_pass

if __name__ == "__main__":
    t0 = time.time()
    result = run_pooled_mining_pass(min_group_size=5, pair_min_group_size=5)
    elapsed = time.time() - t0

    print(f"=== Pooled cross-niche mining — real run, {elapsed:.1f}s ===")
    print(f"tested: {result['tested']}")
    print(f"survivors (BH-significant): {len(result['survivors'])}")
    print(f"pairs_tested: {result['pairs_tested']}")
    print(f"significant_pairs: {len(result['significant_pairs'])}")
    print(f"errors: {len(result['errors'])}")
    if result["errors"]:
        for e in result["errors"]:
            print(f"  ERROR: {e}")

    print()
    print("--- Survivors ---")
    for s in sorted(result["survivors"], key=lambda s: s["p_value"]):
        direction = "outperforms" if s["median_ratio_with"] > s["median_ratio_without"] else "underperforms"
        label = f"{s['column']}.{s['field']}" if s["field"] else s["column"]
        print(
            f"[{label}={s['value']!r}] {direction}: "
            f"{s['median_ratio_with']:.2f}x vs {s['median_ratio_without']:.2f}x "
            f"(p={s['p_value']:.4g}, n_with={s['n_with']}, n_without={s['n_without']})"
        )
        for b in s["niche_breakdown"][:6]:
            print(f"    niche={b['niche']!r} n={b['n']} median_ratio={b['median_ratio']:.2f}x")
        if len(s["niche_breakdown"]) > 6:
            print(f"    ... +{len(s['niche_breakdown']) - 6} more niches")

    print()
    print("--- Significant pairs ---")
    for pc in sorted(result["significant_pairs"], key=lambda pc: pc["p_value"]):
        direction = "outperforms" if pc["median_ratio_with"] > pc["median_ratio_without"] else "underperforms"
        print(
            f"[{pc['a']['mined_from']}={pc['a']['value']!r} AND "
            f"{pc['b']['mined_from']}={pc['b']['value']!r}] {direction}: "
            f"{pc['median_ratio_with']:.2f}x vs {pc['median_ratio_without']:.2f}x "
            f"(p={pc['p_value']:.4g}, n_with={pc['n_with']}, n_without={pc['n_without']})"
        )

    with open("/tmp/pooled_mining_real_result.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print()
    print("Full result written to /tmp/pooled_mining_real_result.json")

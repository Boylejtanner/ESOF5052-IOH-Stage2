"""Print the report's principal aggregate results without loading clinical data."""
# Read the saved aggregate evidence without loading patient data.
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]


def rows(relative_path):
    """Read an aggregate CSV while preserving the committed values."""
    with (ROOT / relative_path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    # Load the recorded settings or metadata for this processing step.
    selection = json.loads((ROOT / "configs" / "selected_features.json").read_text(encoding="utf-8"))
    print("FINAL CONTEXT INPUTS")
    print(selection["integration_status"])
    print(f"  {len(selection['context_values'])} values: " + ", ".join(selection["context_values"]))
    print(f"  {len(selection['availability_flags'])} availability flags: " + ", ".join(selection["availability_flags"]))
    print("\nPRUNING CHECK (all 13 values against each candidate set)")
    for row in rows("results/bshi_input_eda/table_context_pruning_check.csv"):
        if row["metric"] == "auroc":
            print(f"  drop {row['dropped']:34} {row['setting']:29} delta AUROC {float(row['delta']):+.4f}")

    print("\nGRADIENT-BOOSTING VALIDATION COMPARISON")
    print(f"{'Inputs':42} {'Setting':31} {'AUROC':>8} {'AUPRC':>8}")
    for row in rows("results/bshi_input_eda/validation_comparisons.csv"):
        if row["recipe"] not in {"g0", "ind3", "ind3_multiscale"}:
            continue
        if row["setting"] not in {"pooled_validation", "vitaldb_to_mover_validation"}:
            continue
        print(f"{row['recipe']:42} {row['setting']:31} {float(row['auroc']):8.4f} {float(row['auprc']):8.4f}")

    print("\nRECORDED SIX-EPOCH BSHI INPUT TRIALS")
    print("Trial network with the 25-value context; the final network uses the 15-input context.")
    for row in rows("results/train/trials_20261009_111433.csv"):
        print(f"{row['name']:30} AUROC={float(row['val_auroc']):.4f} AUPRC={float(row['val_auprc']):.4f}")

    print("\nFINAL NETWORK (synthetic training-step benchmark, batch 128, bfloat16)")
    bench = json.loads((ROOT / "results" / "final_network" / "benchmark.json").read_text(encoding="utf-8"))
    for name, b in bench.items():
        print(f"  {name:10} {b['parameters']:>10,} parameters  {b['windows_per_s']:>8,.0f} windows/s  {b['peak_vram_gb']:.2f} GB")

    # Store the settings and results as JSON for later inspection.
    print("\nSELECTED OPTIMIZER")
    print(json.dumps(selection["optimizer"], indent=2))
    sweep = rows("results/train/sweep_trials.csv")
    selected = [r for r in sweep if r["name"] in {"adamw_b95_bs128", "adamw_b95_bs128_seed5053"}]
    assert len(selected) == 2, "Expected the two selected-configuration seeds."
    print(f"Two-seed mean AUPRC: {sum(float(r['val_auprc']) for r in selected) / 2:.4f}")
    print("\nSee docs/RESULTS.md for cohort denominators, uncertainty, and evaluation protocols.")


if __name__ == "__main__":
    main()

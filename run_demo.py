"""Compare recall accuracy of a fixed-size recurrent memory, two
memory-caching readouts, and full attention as sequences grow.

Usage:
    python run_demo.py [--plot]
"""

from __future__ import annotations

import argparse

from recall import evaluate, readout_cost

LENGTHS = [32, 64, 128, 256, 512]
METHODS = ["final_state", "residual", "grm", "attention"]
LABELS = {
    "final_state": "vanilla RNN (final state only)",
    "residual": "memory caching: residual sum",
    "grm": "memory caching: gated (GRM)",
    "attention": "full attention (O(L^2))",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true",
                        help="save accuracy curves to results.png")
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--trials", type=int, default=200)
    args = parser.parse_args()

    results = {m: [] for m in METHODS}
    print(f"key/value dim={args.dim}, segments={args.segments}, "
          f"state decay=0.98, {args.trials} trials per point\n")

    header = f"{'seq len':>8} | " + " | ".join(f"{m:>12}" for m in METHODS)
    print(header)
    print("-" * len(header))
    for length in LENGTHS:
        acc = evaluate(length, dim=args.dim, n_segments=args.segments,
                       trials=args.trials)
        for m in METHODS:
            results[m].append(acc[m])
        row = f"{length:>8} | " + " | ".join(f"{acc[m]:>12.2f}" for m in METHODS)
        print(row)

    print("\nPer-query readout cost (multiplies), L=512:")
    for m, cost in readout_cost(512, args.dim, args.segments).items():
        print(f"  {LABELS[m]:<38} ~{cost:,}")

    print(
        "\nTakeaway: the final-state readout forgets early pairs as the\n"
        "sequence outgrows its fixed-size state. Caching a handful of\n"
        "segment checkpoints and gating over them recovers most of the\n"
        "recall gap to full attention at a fraction of the cost."
    )

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m in METHODS:
            ax.plot(LENGTHS, results[m], marker="o", label=LABELS[m])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("sequence length")
        ax.set_ylabel("recall accuracy")
        ax.set_title("Segment-cached memory closes the RNN/attention recall gap")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig("results.png", dpi=150)
        print("\nSaved plot to results.png")


if __name__ == "__main__":
    main()

# Memory caching for recurrent models

A CPU-only numpy demo of **memory caching** for recurrent sequence
models: instead of compressing an entire input into one fixed-size
memory state, split the sequence into segments, checkpoint the memory
state at each segment boundary, and let the readout attend over the
saved checkpoints.

## Why this matters

Linear-time recurrent models (modern RNNs, linear-attention/fast-weight
layers) keep a single fixed-size state. As the sequence grows, new
associations overwrite old ones, which is why these models lag
Transformers on recall-heavy tasks. Full attention fixes recall but
costs $`O(L^2)`$ across all query positions in a sequence of length $`L`$.

Memory caching is the middle ground described in a Google Research
paper on memory-augmented sequence models
([arXiv:2602.24281](https://arxiv.org/abs/2602.24281), from the same
line of work as Titans and MIRAS):

| Architecture | Cost across all query positions at fixed dimension | Recall behaviour |
|---|---|---|
| Standard RNN / linear attention | $`O(L)`$ | forgets early tokens |
| Memory caching (N checkpoints) | $`O(NL)`$ | tunable via N |
| Full attention | $`O(L^2)`$ | near-perfect |

You choose N and smoothly interpolate between RNN-like efficiency and
Transformer-like recall. Hybrid RNN/attention stacks can be seen as an
implicit special case of the same idea.

This repo reproduces that trade-off with a training-free fast-weight
memory (update $`S\leftarrow\lambda S+vk^{\mathsf T}`$, read $`Sq`$) on a synthetic key-value recall
task, comparing four readouts:

1. **final state** – vanilla RNN behaviour, only the last state is visible
2. **residual sum** – simplest caching variant: sum all checkpoints
3. **gated residual memory (GRM)** – input-dependent gates over
   checkpoints (the variant reported to work best; here the gate is a
   training-free readout-magnitude heuristic)
4. **full attention** – the quadratic upper bound

The printed cost summary estimates multiplications **per query**.
For state dimension $`d`$, the final-state read costs $`d^2`$, the checkpoint
estimate is $`Nd^2`$ and full attention costs about $`2Ld`$.

Expected shape of the result: the final-state readout collapses as L
grows past the state's capacity, while the gated cached readout stays
close to full attention at a fraction of the cost.

## Code map

| File | Purpose |
|---|---|
| `memory.py` | Fast-weight recurrence, segment checkpointing, and the four readout strategies |
| `recall.py` | Synthetic key-value recall task, nearest-value decoding, accuracy + cost accounting |
| `run_demo.py` | Runs the length sweep, prints the accuracy table and cost summary, optional plot |
| `requirements.txt` | numpy, matplotlib |

## How the pieces fit

![Memory caching for recurrent models workflow from recall.py to run_demo.py](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python run_demo.py          # accuracy table + cost summary
python run_demo.py --plot   # also saves results.png
```

Useful knobs: `--segments` (N, the recall/cost dial), `--dim` (state
capacity), `--trials`.

## Notes

- The gate in `read_grm` is a stand-in for the learned, input-dependent
  gates in the paper; it keeps the demo free of any training loop while
  preserving the mechanism (per-checkpoint relevance weighting).
- The paper also proposes parameter-interpolation ("memory soup") and
  sparse MoE-style checkpoint routing; both reduce to different ways of
  combining the same cached states shown here.

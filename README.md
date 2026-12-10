# TRACE

TRACE estimates pointwise anomaly scores and per-channel root-cause rankings in a multivariate observation window. Eight SRSA blocks produce two 256-dimensional streams. A shared Unpatch decoder and a two-seed, eight-head pool across observed channels produce an independent system representation at each point.

The anomaly head reads each point directly. The localization head concatenates eight ordered point representations and their eight validity bits, projects them to a 512-dimensional evidence token, and projects keys and values once per window. For each of three rounds, each channel-patch slot recomputes its query and gate from its current state. Channels compete for each evidence patch before the weights are normalized across evidence time. A shared GRUCell receives the normalized evidence-injected residual and its own previous memory. Memory starts at zero for each slot and persists across rounds. Only third-round logits feed the masked log-mean-exp root readout. The masked view shares the encoder and Unpatch and reconstructs the observed scalars of the selected patches.

| Configuration | Value |
|---|---|
| Architecture ID | `srsa-acer-gru-w256-v1` |
| Trainable parameters, joint training | 32,397,899 |
| Parameters after inference export | 31,871,818 |
| Published training release | `replacement-2016k-v2`, 2,016,000 training windows |
| Optimization | Fresh initialization, seed 17, AdamW, peak LR 0.0003, 3,000 warmup steps, cosine decay to 0.00003 |
| Training budget | Six H100s, global batch 24, 30,000 updates, 720,000 window exposures |
| Objectives | Window-level ZLPR, observed-point BCE and masked-scalar MSE, each with coefficient 1 |
| Checkpoints | Recovery every 1,000 steps, full selection at 8k, 16k, 24k and 30k |

## Model and checkpoints

```python
from shifted_attention import TraceConfig, SRSAACER

model = SRSAACER(TraceConfig())
out = model(values, observed, time, channel_valid, row_valid, tasks="both")
# Point outputs [batch, time], root outputs [batch, channels], each with a validity mask.
```

The task selector accepts `both`, `tsad` and `rca`. A clean inference window resets the three-round state. Localization uses the actual point-level observation mask. Historical [SRSA](SRSA-BASELINE.md) and [patch-level ACER](ACER-BASELINE.md) checkpoints retain their original architecture IDs and strict loading paths. The benchmark protocol uses 2,048/512 TSAD sliding windows and the established 512/128 event-localization subwindows unless a specific dataset protocol overrides them.

## Verification and launch

Install the dependencies in `pyproject.toml`. Run `python -m pytest -q` from the repository root. The TRACE oracle tests cover input/parameter gradients, GRU gate equations, feedback across iterations, ordered evidence, empty inputs and task-specific parameter isolation.

On the training node, the launcher expects the project environment, released corpus and data-reader cache listed in `launch_trace/node.sh`. Set `EXPECTED_SHA` to the verified GitHub commit and `ARTIFACTS` to a fresh output directory for that commit. Use `bash launch_trace/node.sh qualify` to measure numerical equivalence, device-specific capacity, real dual-view optimizer updates and evaluation cost. Then run `bash launch_trace/node.sh train`. The production gate uses the recorded commit, all six GPU identities, complete update timings and the 72-hour total budget. `bash launch_trace/node.sh resume` resumes a matching run. Evaluation policies and measured memory/throughput receipts belong to the particular hardware allocation and run.

Source lineage: [SRSA a972ea3](https://github.com/ayumurephael/SRSA/commit/a972ea314620b104a7f767b6911d28d908308c49) and [SRSA-ACER 1775534](https://github.com/ayumurephael/SRSA-ACER/commit/17755345e18238fdf125ab91ae021cfb21942231).

# SelectPFN on L4

**Throughput increased by 13.6%** across the two validation windows combined. This reduced the time for the same number of updates in those windows by 12.0%.

For the main model, I selected “Retain more activations” with 5 data loading workers and up to 2 prefetched batches per worker.

## Protocol and checks

I resumed the main model from the verified checkpoint at 48,067 steps, including the AdamW state and learning rate schedule. The reference uses PyTorch, BF16 mixed precision, fused AdamW, five workers and two prefetched batches per worker. The model has six layers and a width of 128. It targets 350,000 cells per update, with online table generation, model subsampling and gradient clipping at 1. The microbatch cap changes only how the work within an update is split. I followed the training section of [SelectPFN, version 1](https://arxiv.org/abs/2610.21950v1).

Steps 1 to 36,662 used an A100 with BF16. Steps 36,663 to 48,067 used a T4 with FP16. I started each benchmark from the same checkpoint and discarded the trial updates. The model with batches of 16,000 cells is a separate experiment.

The 40 paired batches contain 3,682 tasks and 14,032,839 cells. Each of two timed passes in opposite orders used 12 batches from the second phase and 24 from the third. Twelve independent numerical checks included four high-dimensional cases. The maximum absolute differences allowed for the selection and prediction losses were 0.001 and 0.005, respectively. Relative differences could reach at most 2.5% for gradients and 5% for the update, with no mask changes.

At a cap of 380,000 cells, [983 of the remaining 31,933 updates](partitions.json) require multiple microbatches, or 3.08%. Before the trials, I used table dimensions alone to select batches that included one such split among 36 timed batches and two among four high-dimensional cases. These few cases let me check the code but limit the precision of the estimated gain from splitting alone.

The NVIDIA L4 GPU has 23.7 GB of memory. I used PyTorch 2.14.1+cu130 and CUDA 13.0. The repeated reference check meets the numerical thresholds. The variants share 40 batch hashes on this machine. Regenerating the inputs on the Mac reproduced 19 batches byte for byte. The hashes cover only data generated for this reproduction.

I compared the Mac and Colab inputs for 3,682 simulated tasks. Relevance labels agree for all 91,893 variables. The forced masks and subset draws agree. All 14,032,839 values for the predictors match byte for byte. For the responses, 737 of 637,549 values differ. The largest absolute difference is 4.77e-07. [Details by batch and component](input-parity.json)

## Time per update

I timed tensor transfers, the forward and backward passes, gradient computation and AdamW. I excluded CPU task generation. Relative throughput is the reference time divided by the variant time for the same batches. The 95% bounds come from 5,000 paired bootstrap resamples of the 36 batches, keeping the two passes together. They do not measure variation across machines.

| Variant | Steps/h | Relative throughput | 95% bounds | Peak GB | Mask changes¹ | Numerical criteria met |
|---|---:|---:|---:|---:|---:|---|
| Automatic PyTorch settings | 3,209 | ×1.000 | 1.000 – 1.000 | 10.36 | 0 | Yes |
| Retain more activations | 3,619 | ×1.128 | 1.100 – 1.155 | 17.78 | 0 | Yes |
| FlashAttention without a mask | 3,203 | ×0.998 | 0.998 – 0.999 | 10.36 | 0 | Yes |
| Memory-efficient attention for sequences of length ≤ 64 | 3,513 | ×1.095 | 1.072 – 1.116 | 10.36 | 1 | No |
| LayerNorm without automatic promotion | — | — | — | — | — | Incomplete trial |
| Microbatch cap of 520,000 cells | 3,186 | ×0.993 | 0.982 – 0.998 | 10.36 | 0 | No |
| Skip one context copy | 3,201 | ×0.997 | 0.997 – 0.998 | 10.36 | 0 | Yes |
| Compile the MLP | 3,399 | ×1.059 | 1.055 – 1.063 | 9.99 | 0 | No |

¹ Maximum number of decisions per batch that differ from the reference. Selection also requires an overall gain of at least 3%, a gain on each pass, no slowdown in the third phase, at most a 5% slowdown in the second phase and peak usage below 90% of GPU memory. I selected “Retain more activations” for validation.

## Training with data loading

The two windows measured 48 and 64 updates, each after 13 warm-up steps. Both started from copies of the same model at step 48,067. I checked the counters, learning rates and batch order. Adopting a change requires an overall gain of at least 2.5% and a gain in both windows. Loss differences must stay below 0.002 and 0.01. The final distance from the reference weights must be at most 8% of the distance the reference weights traveled.

| Variant | Workers | Prefetch per worker | Steps/h | Time waiting for data | Relative weight difference | Both windows passed |
|---|---:|---:|---:|---:|---:|---|
| Automatic PyTorch settings | 5 | 2 | 2,583 | 0.0% | 0.000% | Yes |
| **Retain more activations** | 5 | 2 | 2,935 | 0.0% | 6.850% | Yes |
| Retain more activations | 8 | 2 | 2,934 | 0.0% | 6.601% | Yes |
| Retain more activations | 5 | 8 | 2,932 | 0.0% | 8.790% | No |
| Retain more activations | 8 | 8 | 2,932 | 0.0% | 7.903% | Yes |

These end-to-end measurements cover the second phase. The cost per step may change from step 53,335, when tables can have up to 500 columns. Isolated third-phase batches cannot establish throughput over the training run.

## Verified progress and budget

I verified **80,000 / 80,000 steps** in the export, covering 10,320,375 tasks and 27,999,116,703 cells. The deterministic schedule projects 10,320,375 tasks and 27,999,116,703 cells by the end of 80,000 steps. These projections use only table dimensions.

The 31,933 additional steps in the export took 8.92 hours of measured training time, or 3,579 steps/h including data loading delays. The compute unit ledger also accounts for time connected outside training.

On 2026-12-29 at 07:05:33 UTC, I estimated that 50.23 units remained under the cumulative cap of 150 units. Setting aside a reserve of 8 units left 42.23 units available. I used the more conservative of two estimates, one based on connection time and the other on balance changes adjusted for the subscription change.

## Verification files

[Regenerated batches](../a100-local-inputs.json) · [Schedule](../stream_check.csv) · [Budget](allowance.json) · [Timings and differences](measures.csv) · [Analysis](audit.json) · [Raw measurements](SelectPFN-L4-paired-48067.json) · [Configuration validation](pipeline.csv) · [Trial logs](SelectPFN-L4-validation-48067.json)

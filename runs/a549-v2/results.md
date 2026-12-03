# A549 v2: interim result

The first Colab attempt saved no complete model prediction (0/4 planned batches). The final recorded output was during decoder/reference downloads. Neither a completed batch nor its remote metadata was found; the precise cause was not established. This is an execution outcome, not a model accuracy result.

## Mean-response baseline only

| Drug | Control input | Spearman ρ | Direction matches, top 50 measured changes |
|---|---:|---:|---:|
| Trametinib | 0 | 0.0371 | 10/50 |
| Trametinib | 1 | 0.0433 | 11/50 |
| Vorinostat | 0 | 0.1200 | 32/50 |
| Vorinostat | 1 | 0.1270 | 32/50 |

These are descriptive baseline statistics against independent public A549 measurements using the shared gene set for each comparison. The two inputs are not independent biological replicates. There is no model-versus-baseline comparison yet. See [spec.json](spec.json) for the sources and definitions.

For a rerun, verify decoder/reference downloads separately before loading the inference job, then execute and validate a single end-to-end checkpoint before increasing the batch count.

# A549 known-response check (v2)

Two approved drugs, two official A549 Tahoe control profiles per drug.
Each inference is a separate Colab call, with validated outputs fetched before
going on. Re-running skips all jobs with a verified COMPLETE marker.

| Drug | Observed data | Measured negative control |
| --- | --- | --- |
| Vorinostat (SAHA) | sci-Plex 2 / GSE139944, 1 µM, 24 h | SAHA 0 µM wells from that experiment |
| Trametinib | GSE197555, 100 nM, 24 h | A549 DMSO samples from the same series |

The model input is the official Tahoe A549 example, not a sample from either
observational cohort. Compare **direction/rank**, not absolute expression or
fold-change calibration across assays. Evaluate the full decoded delta and the
Tahoe mean-shift baseline on the same genes. Use aggregate responses, not
individual cells as independent replicates. This is a known-response check,
not a trial of unseen drugs or assay transfer.

Sources: [Sci-Plex original](https://doi.org/10.1126/science.aax6234),
[scPerturb download](https://zenodo.org/records/10044268),
[GSE197555](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE197555),
[CellGemma model card](https://huggingface.co/google/cellgemma-e4b).

The manifest declares the well/sample IDs, biological units and scoring rules.
Raw output is archived separately from this public repository.

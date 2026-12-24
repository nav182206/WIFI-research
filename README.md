# Occupancy-Gated Wi-Fi CSI Sensing Research

Companion repository for the IEEEtran paper on occupancy-gated Wi-Fi CSI sensing for privacy-preserving monitoring of prolonged solo stay.

## Folder Structure
- \code/\ — Training, evaluation, gate-replay, and audit scripts.
- \udits/\ — Step 2 verification JSONs (\step2a_gate_sweep.json\, \step2b_d1_context.json\, \step2c_source_probe.json\, \step2d_baseline_timing.json\).
- \graphs/\ — Figures grouped by domain (\d1/\, \d2/\, \d3/\, \overall/\).
- \data/\ — Processed datasets and evaluation JSONs split into \d1/\, \d2/\, and \d3/\.
- \paper/\ — LaTeX source and compiled PDF.

## Excluded Large Files (>100 MB GitHub Limit)
Two raw arrays are kept locally and excluded via \.gitignore\:
- \data/d1/ut_har_X_train.npy\ (273.08 MB)
- \data/d2/nist_breathesmart_X.npy\ (422.49 MB)

All remaining evaluation arrays, labels, and Step 2 audit outputs are included in the repository.

# Occupancy-Gated Wi-Fi CSI Sensing for Privacy-Preserving Monitoring of Prolonged Solo Stay and Early Signs of Social Withdrawal

**Authors:** Guruprakash J., Naveen A., Krithika L.B.  
**Affiliations:** SCOPE, VIT-AP University (Amaravati, Andhra Pradesh, India) & SCORE, VIT (Vellore, Tamil Nadu, India)

Companion repository for the IEEEtran manuscript (Japan 23-12.pdf). The framework pairs an outdoor doorway occupancy counter with a camera-free indoor Wi-Fi Channel State Information (CSI) pipeline so indoor sensing is gated by household occupancy (n = 0, n = 1, n > 1) rather than capturing indoor video.

## Framework Overview
- **n = 0 (Empty / S0):** Indoor CSI inference idles; solo-stay timer pauses for short absences (< 1 h) or resets for longer ones.
- **n = 1 (Solo / S1):** Runs shared-encoder multi-head (SE-MH) CSI inference across D1, D2, and D3 as non-triggering context while accumulating a solo-stay timer toward a configurable check-in threshold (48 h default; up to 72 h).
- **n > 1 (Group / S2):** Resets the solo-stay timer, suspends per-person CSI inference, and reports only occupancy count plus coarse household Active/Rest status.

*Note:* This system is a non-clinical, privacy-preserving check-in aid, not a clinical diagnosis or measure of loneliness.

## Repository Layout
- code/ - Training, evaluation, gate-replay, and audit scripts.
- udits/ - Verification JSONs (step2a_gate_sweep.json, step2b_d1_context.json, step2c_source_probe.json, step2d_baseline_timing.json).
- graphs/ - Figures organized by d1/, d2/, d3/, and overall/.
- data/ - Processed arrays and evaluation outputs split into d1/, d2/, and d3/ (harmonized (N, 200, 90) loat32 CSI windows where applicable).
- paper/ - Manuscript source (.tex) and compiled PDF (Japan 23-12.pdf).

## Benchmark Highlights (SE-MH)
| Domain / Task | Split / Evaluation | Sample Size | Key Metrics |
| :--- | :--- | :--- | :--- |
| **D1: Activity (4 classes)** | Stratified 5-fold CV (w=1) | n = 4,898 | 94.77% acc, 0.9488 Macro-F1 |
| **D1: Activity (4 classes)** | Contiguous per-source (w=1 / w=5) | n_test = 980 | 95.51% (0.7777 F1) / 98.78% (0.8905 F1) |
| **D2: Source / Config** | Stratified 5-fold CV | n = 6,459 | 98.75% acc, 0.7459 Macro-F1 |
| **D3: Coarse 2D Loc.** | 5-fold OOF / 15% holdout | n = 1,181 / 178 | 7.58 m / 7.22 m mean (7.35 m / 6.68 m med.) |

## Excluded Large Files & Disclosures
- **GitHub 100 MB limit:** data/d1/ut_har_X_train.npy (273.08 MB) and data/d2/nist_breathesmart_X.npy (422.49 MB) remain local and are excluded via .gitignore.
- **D2 caveats:** Dominated by dataset/configuration imbalance (config0001 = 6,153 of 6,459 samples; a mean-amplitude linear probe separates Intel Respiratory from NIST BreatheSmart at 100% 5-fold accuracy), so it is reported as a source/configuration benchmark rather than validated respiration-rate regression.
- **D3 caveats:** Does not consistently beat room-center baselines (OOF: 7.58 m vs. 7.56 m; holdout: 7.22 m vs. 7.29 m).
- **Deployment status:** Gate timing/replay checks are simulated; live doorway hardware drift, guest-stayover edge cases, and single-task CNN/MLP latency benchmarks remain future work.

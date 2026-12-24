\# Occupancy-Gated Wi-Fi CSI Sensing



\[!\[Paper](https://img.shields.io/badge/Manuscript-Japan%2023--12.pdf-0f766e?style=flat-square)](#)

\[!\[Privacy Gate](https://img.shields.io/badge/Occupancy%20Gate-0%20%7C%201%20%7C%20%3E1-1e293b?style=flat-square)](#how-the-gate-works)

\[!\[Audit Status](https://img.shields.io/badge/Audit-Leakage%20%26%20Imbalance%20Checked-b45309?style=flat-square)](#honest-audit-notes)



Privacy-preserving solo-stay check-in framework pairing an outdoor doorway counter with multi-domain Wi-Fi CSI sensing—built to flag prolonged isolation without putting cameras inside the home\[cite: 1].



> \*\*Implementation note:\*\* The manuscript frames the architecture around a shared-encoder multi-head (SE-MH) 1-D CNN over `200 × 90` CSI windows, while the current `code/` benchmark runners execute scikit-learn `HistGradientBoosting` models on extracted window features (plus `RandomForestRegressor` in one runner)\[cite: 1]. Both are kept in view so the repo stays auditable.



\---



\## Visual Walkthrough



| Gate Concept (Fig. 1) | D1 Activity Confusion (Fig. 2) | D3 Error CDF (Fig. 3) |

| :---: | :---: | :---: |

| !\[Occupancy-Gated Framework](graphs/overall/1.png) | !\[D1 Confusion Matrix](graphs/d1/fig\_d1\_confusion.png) | !\[D3 Error CDF](graphs/d3/fig\_d3\_cdf.png) |

| \*Idle (`N=0`), solo CSI + 48 h timer (`N=1`), reset/summary (`N>1`)\* | \*Contiguous split, `w=5` smoothing (`n=980`)\* | \*5-fold OOF (`7.35 m`) vs. 15% holdout (`6.68 m`)\* |



Audit companions under `graphs/` (not numbered as paper figures): `graphs/overall/overall\_summary\_all\_domains.png` and `graphs/d2/d2\_summary\_audit.png`.



\---



\## How the Gate Works



\* \*\*Empty (`n = 0`)\*\*: Indoor CSI inference stays idle.

\* \*\*Solo (`n = 1`)\*\*: D1–D3 run as context while a solo-stay timer accumulates (default check-in threshold `48 h`, configurable up to `72 h`, with `d = 3 min` debounce and `τ\_out = 1 h` absence pause/reset).

\* \*\*Group (`n > 1`)\*\*: Timer resets, per-person CSI heads suspend, and only occupancy plus coarse room `Active/Rest` is reported.

\* \*\*Simulated trace\*\*: Over a 5-day trace (1-min steps, 40-min paused absence, 150-min reset, 60-min visit reset), the gate logged 3 accepted non-solo transitions, 1 crossing of `48 h`, and ended at `60.63 h`.



\---



\## Results at a Glance



| Domain | Scope | Split / Setting | `n` | Headline | Context \& Baseline |

| :--- | :--- | :--- | :---: | :--- | :--- |

| \*\*D1\*\* | 4-class activity (`empty`, `sitting`, `standing`, `walking`) | 5-fold stratified CV (`w=1`) | `4,898` | \*\*94.77%\*\* (`0.9488` Macro-F1) | Contiguous (`n\_test=980`): \*\*95.51%\*\* (`0.7777`, `w=1`) / \*\*98.78%\*\* (`0.8905`, `w=5`) |

| \*\*D2\*\* | Source / config tags (NIST + Intel Respiratory) | 5-fold stratified CV | `6,459` | \*\*98.75%\*\* (`0.7459` Macro-F1) | `config0001` is `6,153` (`95.26%`); 1,024-feat logistic probe: `99.09%` / `0.8173` |

| \*\*D3\*\* | Coarse 2D `(x, y)` in `\[1,21]×\[1,23] m` | 5-fold OOF | `1,181` | \*\*7.3455 m\*\* med (`7.5823` mean, `12.8979` p90) | Room-center OOF: `7.3142 m`; 15% holdout (`n=178`): `6.6801 m` vs. `6.6164 m` |



\### D2 Per-Class Probe (`n = 6,459`, 5-Fold OOF)



| Label | Support | Precision | Recall | F1 |

| :--- | :---: | :---: | :---: | :---: |

| `config0001` | `6,153` | `1.0000` | `1.0000` | `1.0000` |

| `wisense26paper` | `138` | `0.7881` | `0.8623` | `0.8235` |

| `empty` | `81` | `0.8630` | `0.7778` | `0.8182` |

| `ifcomputer` | `53` | `0.7903` | `0.9245` | `0.8522` |

| `onesittingonewalking` | `34` | `0.8000` | `0.4706` | `0.5926` |



\---



\## Honest Audit Notes



\* \*\*D2 is not clinical breathing-band classification\*\*: Majority source separation drives accuracy; a mean-amplitude linear probe separates Intel Respiratory from NIST BreatheSmart at `100%` 5-fold accuracy\[cite: 1].

\* \*\*D3 stays near room centroids\*\*: OOF and holdout errors track close to a training-fold room-center baseline rather than fine-grained localization\[cite: 1].

\* \*\*Large files stay local\*\*: Arrays above GitHub's 100 MB cap (`data/d1/ut\_har\_X\_train.npy`, `data/d2/nist\_breathesmart\_X.npy`) are omitted from the remote; JSON summaries, `data/d3/d3\_err\_oof.npy`, and `data/predictions/d1/` remain\[cite: 1].



\---



\## Reproduce



```powershell

cd C:\\Users\\suria\\WIFI-research

python .\\code\\collect\_all\_d1\_d2\_d3.py

python .\\code\\compute\_d3\_median\_and\_table.py

python .\\code\\run\_d1\_d2\_d3\_coords.py




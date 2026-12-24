cd C:\\Users\\suria\\WIFI-research



@'

\# Occupancy-Gated Wi-Fi CSI Sensing (`WIFI-research`)



Companion repository for the manuscript \*\*Occupancy-Gated Wi-Fi CSI Sensing for Privacy-Preserving Monitoring of Prolonged Solo Stay and Early Signs of Social Withdrawal\*\* (VIT-AP University \& VIT).



> \*\*Audit \& Transparency Note:\*\* The benchmark scripts in `code/` that compute the reported D1/D2/D3 metrics use scikit-learn \*\*`HistGradientBoosting`\*\* estimators (`HistGradientBoostingClassifier` and multi-output `HistGradientBoostingRegressor`, with `RandomForestRegressor` in one runner) on extracted window features—\*\*not\*\* a standalone PyTorch \*\*SE-MH\*\* 1-D CNN module. This distinction is documented explicitly for faculty review.



\---



\## Headline Results \& Known Caveats



| Domain | Task / Benchmark | Split / Setting | $n$ | Headline Metric | Caveats / Baselines |

| :--- | :--- | :--- | :---: | :--- | :--- |

| \*\*D1\*\* | 4-class Activity Recognition | Stratified 5-fold CV ($w=1$) | `4,898` | \*\*94.77% acc\*\* (0.9488 Macro-F1) | Contiguous $w=1$: 95.51% (0.7777 F1); $w=5$: 98.78% (0.8905 F1), $n\_{\\text{test}}=980$ |

| \*\*D2\*\* | Source / Config Classification | Stratified 5-fold CV | `6,459` | \*\*98.75% acc\*\* (0.7459 Macro-F1) | Dominated by `config0001` (`6,153`, 95.26%); not validated clinical breathing bands |

| \*\*D3\*\* | Coarse 2D Localization $(x, y)$ | 5-fold OOF | `1,181` | \*\*7.35 m median\*\* (7.58 m mean, 12.90 m p90) | Near room-center baseline (7.31 m median); 15% holdout med. = 6.68 m ($n=178$) |



\---



\## Repository Structure



```text

WIFI-research/

├── code/

│   ├── collect\_all\_d1\_d2\_d3.py         # Consolidated D1/D2/D3 5-fold \& contiguous evaluation

│   ├── compute\_d3\_median\_and\_table.py  # D3 OOF median/mean error \& summary table generator

│   ├── run\_d1\_d2\_d3\_coords.py          # D1/D2/D3 runner; exports D3 OOF error array

│   ├── run\_d1\_d2\_d3\_fast.py            # Fast multi-domain benchmark runner

│   └── run\_d1\_d2\_d3\_quick.py           # Quick multi-domain benchmark runner

├── data/

│   ├── d1/                             # results\_d1\_\*.json, step2b\_d1\_context.json, ut\_har\_\* arrays

│   ├── d2/                             # results\_d1\_d2\_d3\_quick.json, intel\_respiratory\_\*, nist\_breathesmart\_y

│   ├── d3/                             # results\_d3\_spatial.json, d3\_err\_oof.npy, csi\_indoor\_loc\_\*

│   └── predictions/d1/                 # d1\_oof\_pred.npy, d1\_y\_true.npy

├── audits/

│   ├── step2a\_gate\_sweep.json          # Occupancy gate threshold/debounce sweep

│   ├── step2b\_d1\_context.json          # D1 context check

│   ├── step2c\_source\_probe.json        # D2 source separability probe

│   └── step2d\_baseline\_timing.json     # Baseline runtime metrics

└── graphs/

&#x20;   ├── overall/

&#x20;   │   ├── 1.png                       # Paper Fig. 1: occupancy-gated framework diagram

&#x20;   │   └── overall\_summary\_all\_domains.png  # All-domain summary chart (repo audit visual)

&#x20;   ├── d1/

&#x20;   │   └── fig\_d1\_confusion.png        # Paper Fig. 2: D1 normalized confusion matrix (w=5)

&#x20;   ├── d2/

&#x20;   │   └── d2\_summary\_audit.png        # D2 imbalance \& per-class F1 audit chart

&#x20;   └── d3/

&#x20;       └── fig\_d3\_cdf.png              # Paper Fig. 3: D3 empirical error CDF (med = 7.35 m)




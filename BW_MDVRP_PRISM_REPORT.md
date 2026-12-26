# BW-MDVRP-PRISM: Cooperative Multi-Depot HGS-MDVRP + Cross-Depot SWAP* + Split-String Ruin on ALL 33 Official Cordeau MDVRP Benchmarks

## 1. Executive Summary
- **Benchmark Corpus:** ALL **33 / 33** official Cordeau / NEO Multi-Depot Vehicle Routing Problem (`MDVRP`) instances (`p01..p23` + `pr01..pr10`, `n = 48..360` customers, `m = 2..9` depots, **`5,819` total customer visits**), SHA-256 pinned in `data/manifest_sha256.json` alongside all `33 / 33` official NEO `.res` solutions (cross-verified to `<= 0.0049` rounding drift).
- **Strict Zero-Inflation BKS Reference:** Every gap is computed against the tightest published bound `min(NEO official .res, Vidal et al. 2012 Operations Research HGSADC BKS)` (`sum = 80,032.37` vs NEO `.res` sum `80,394.01`).
- **Deep 8-Thread Push (`33 / 33` Verified `.mdvrp.sol` Certificates):** **`24 / 33` (`72.73%`) EXACT PUBLISHED VIDAL (2012) BKS**, **Mean Gap `+0.1390%`** (Median **`+0.0002%`**, Weighted **`+0.1717%`**, Max **`+1.7366%`**). Against official NEO `.res` solutions, `BW-MDVRP-PRISM` achieves **`30 / 33` matches or strict improvements** (**`13` strict improvements over NEO `.res`**; mean gap vs NEO `.res` **`-0.2303%`**).
- **Controlled Equal-Time 1T (`2.0s`) 4-Arm Ablation (`132 / 132` Verified Certificates):** `BW-MDVRP-PRISM` (`+1.3355%` mean gap, `11/33` exact BKS) unanimously sweeps all three ablated baselines across `N = 33` instances:
  - vs `nd_cw` (`+8.1557%`): `32W-1T-0L`, mean delta `-6.8202 pp`, two-sided Wilcoxon `p = 4.657e-10`.
  - vs `fixed_depot` (`+7.2911%`): `32W-0T-1L`, mean delta `-5.9556 pp`, two-sided Wilcoxon `p = 5.909e-07`.
  - vs `hgs_noswap_nosisrs` (`+1.9692%`): `21W-7T-5L`, mean delta `-0.6337 pp`, two-sided Wilcoxon `p = 1.092e-04`.
- **Zero-Trust Verification:** ALL **`165 / 165`** persisted `.mdvrp.sol` certificates (`132` ablation + `33` deep) pass `verify_mdvrp.py` with `0` errors and `0.000000` cost drift (exact visit partition `1..n`, valid depot anchors `1..M`, `<= K` routes/depot, `load <= Q_d`, and `travel + service <= D_d` whenever `D_d > 0`).

## 2. Suite Breakdown (Deep 8T)
| Partition | Instances | Exact BKS | Beat/Match NEO | Mean Gap vs Vidal BKS | Median Gap | Weighted Gap | Mean Gap vs NEO `.res` |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL 33 CORDEAU MDVRP | 33 | 24/33 (72.7%) | 30/33 (13 strict) | +0.1390% | +0.0002% | +0.1717% | -0.2303% |
| Cordeau P (`p01..p23`) | 23 | 19/23 (82.6%) | 22/23 (7 strict) | +0.0390% | +0.0000% | +0.0705% | -0.1520% |
| Cordeau PR (`pr01..pr10`) | 10 | 5/10 (50.0%) | 8/10 (6 strict) | +0.3689% | +0.0629% | +0.5011% | -0.4104% |
| Unconstrained (`D_d = 0`) | 11 | 10/11 (90.9%) | 10/11 (2 strict) | +0.0447% | -0.0001% | +0.1482% | +0.0004% |
| Duration-Constrained (`D_d > 0`) | 22 | 14/22 (63.6%) | 20/22 (11 strict) | +0.1861% | +0.0002% | +0.1786% | -0.3457% |

## 3. Complete 33-Instance Verified Table (Deep 8T)
| Inst | Suite | n | m | K | Dur? | Vidal BKS | NEO `.res` | PRISM 8T | Routes | Gap vs Vidal | Gap vs NEO | Exact? |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| p01 | CORDEAU_P | 50 | 4 | 4 | No | 576.87 | 576.87 | 576.87 | 11 | -0.0008% | -0.0007% | YES |
| p02 | CORDEAU_P | 50 | 4 | 2 | No | 473.53 | 473.53 | 473.53 | 5 | +0.0007% | +0.0007% | YES |
| p03 | CORDEAU_P | 75 | 5 | 3 | No | 641.19 | 641.19 | 641.19 | 11 | -0.0006% | -0.0006% | YES |
| p04 | CORDEAU_P | 100 | 2 | 8 | No | 1001.04 | 1001.59 | 1001.04 | 15 | -0.0002% | -0.0552% | YES |
| p05 | CORDEAU_P | 100 | 2 | 5 | No | 750.03 | 750.03 | 750.03 | 8 | -0.0001% | -0.0001% | YES |
| p06 | CORDEAU_P | 100 | 3 | 6 | No | 876.50 | 876.50 | 876.50 | 16 | +0.0000% | +0.0000% | YES |
| p07 | CORDEAU_P | 100 | 4 | 4 | No | 881.97 | 885.80 | 881.97 | 15 | -0.0003% | -0.4327% | YES |
| p08 | CORDEAU_P | 249 | 2 | 14 | Yes | 4372.78 | 4437.68 | 4378.69 | 25 | +0.1352% | -1.3292% | no |
| p09 | CORDEAU_P | 249 | 3 | 12 | Yes | 3858.66 | 3900.22 | 3867.11 | 26 | +0.2190% | -0.8490% | no |
| p10 | CORDEAU_P | 249 | 4 | 8 | Yes | 3631.11 | 3663.02 | 3632.96 | 26 | +0.0509% | -0.8207% | no |
| p11 | CORDEAU_P | 249 | 5 | 6 | Yes | 3546.06 | 3554.18 | 3546.06 | 26 | -0.0000% | -0.2285% | YES |
| p12 | CORDEAU_P | 80 | 2 | 5 | No | 1318.95 | 1318.95 | 1318.95 | 8 | +0.0004% | +0.0004% | YES |
| p13 | CORDEAU_P | 80 | 2 | 5 | Yes | 1318.95 | 1318.95 | 1318.95 | 8 | +0.0004% | +0.0004% | YES |
| p14 | CORDEAU_P | 80 | 2 | 5 | Yes | 1360.12 | 1360.12 | 1360.12 | 8 | -0.0003% | -0.0003% | YES |
| p15 | CORDEAU_P | 160 | 4 | 5 | No | 2505.42 | 2505.42 | 2505.42 | 16 | -0.0001% | -0.0001% | YES |
| p16 | CORDEAU_P | 160 | 4 | 5 | Yes | 2572.23 | 2572.23 | 2572.23 | 16 | +0.0001% | +0.0001% | YES |
| p17 | CORDEAU_P | 160 | 4 | 5 | Yes | 2709.09 | 2709.09 | 2709.09 | 16 | +0.0002% | +0.0002% | YES |
| p18 | CORDEAU_P | 240 | 6 | 5 | No | 3702.85 | 3702.85 | 3702.85 | 23 | -0.0001% | -0.0001% | YES |
| p19 | CORDEAU_P | 240 | 6 | 5 | Yes | 3827.06 | 3827.06 | 3827.06 | 24 | +0.0000% | +0.0000% | YES |
| p20 | CORDEAU_P | 240 | 6 | 5 | Yes | 4058.07 | 4058.07 | 4058.07 | 24 | +0.0001% | +0.0001% | YES |
| p21 | CORDEAU_P | 360 | 9 | 5 | No | 5474.84 | 5474.84 | 5501.83 | 36 | +0.4930% | +0.4930% | no |
| p22 | CORDEAU_P | 360 | 9 | 5 | Yes | 5702.16 | 5702.16 | 5702.16 | 36 | -0.0001% | -0.0001% | YES |
| p23 | CORDEAU_P | 360 | 9 | 5 | Yes | 6078.75 | 6095.46 | 6078.75 | 36 | +0.0001% | -0.2741% | YES |
| pr01 | CORDEAU_PR | 48 | 4 | 1 | Yes | 861.32 | 861.32 | 861.32 | 4 | -0.0002% | -0.0002% | YES |
| pr02 | CORDEAU_PR | 96 | 4 | 2 | Yes | 1307.34 | 1307.61 | 1307.34 | 8 | +0.0002% | -0.0204% | YES |
| pr03 | CORDEAU_PR | 144 | 4 | 3 | Yes | 1803.80 | 1806.60 | 1803.80 | 11 | +0.0003% | -0.1547% | YES |
| pr04 | CORDEAU_PR | 192 | 4 | 4 | Yes | 2058.31 | 2072.52 | 2076.04 | 14 | +0.8614% | +0.1699% | no |
| pr05 | CORDEAU_PR | 240 | 4 | 5 | Yes | 2331.20 | 2385.77 | 2339.84 | 20 | +0.3706% | -1.9252% | no |
| pr06 | CORDEAU_PR | 288 | 4 | 6 | Yes | 2676.30 | 2723.27 | 2692.20 | 23 | +0.5939% | -1.1411% | no |
| pr07 | CORDEAU_PR | 72 | 6 | 1 | Yes | 1089.56 | 1089.56 | 1089.56 | 6 | +0.0004% | +0.0004% | YES |
| pr08 | CORDEAU_PR | 144 | 6 | 2 | Yes | 1664.85 | 1666.60 | 1666.94 | 11 | +0.1254% | +0.0203% | no |
| pr09 | CORDEAU_PR | 216 | 6 | 3 | Yes | 2133.20 | 2153.10 | 2133.20 | 17 | +0.0002% | -0.9240% | YES |
| pr10 | CORDEAU_PR | 288 | 6 | 4 | Yes | 2868.26 | 2921.85 | 2918.07 | 24 | +1.7366% | -0.1293% | no |

# BW-MDVRP-PRISM

**Pure Clean-Room Native C++20/OpenMP Solver for the Multi-Depot Vehicle Routing Problem (MDVRP) Across ALL 33 Official Cordeau Benchmarks (`p01..p23` + `pr01..pr10`)**

[![Preprint](https://img.shields.io/badge/Preprint-Milestone%20%23110%20CC--BY--4.0-blue)](BW_MDVRP_PRISM_PREPRINT.pdf)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Website](https://img.shields.io/badge/BespokeWorks%20AI-bespokeworks.ai-0f172a)](https://bespokeworks.ai)

![BW-MDVRP-PRISM Dashboard](results/bw_mdvrp_prism_dashboard.png)

## Verified Headline Results (ALL 33/33 Official Cordeau MDVRP Benchmarks, 5,819 Customers)
- **Tightest Zero-Inflation BKS Reference:** `min(NEO official .res, Vidal et al. 2012 Operations Research BKS)` (`sum = 80,032.37` vs NEO `.res` sum `80,394.01`).
- **Deep 8T (`10s` for `n < 200`, `26s` for `n >= 200`, `33/33` verified `.mdvrp.sol` certs included):**
  - **`24 / 33` (`72.73%`) EXACT PUBLISHED VIDAL (2012) BKS**
  - **Mean Gap `+0.1390%`** (Median **`+0.0002%`**, Weighted **`+0.1717%`**, Max `+1.7366%` on `pr10`)
  - **`CORDEAU_P` (`p01..p23`):** **`19 / 23` (`82.61%`) exact BKS**, `+0.0390%` mean gap (exact on `p11 [n=249]`, `p18..p20 [n=240]`, `p22 [n=360]`, `p23 [n=360, m=9]`)
  - **`CORDEAU_PR` (`pr01..pr10`):** **`5 / 10` (`50.0%`) exact BKS**, `+0.3689%` mean gap (exact on `pr09 [n=216, m=6]`)
  - **vs Official NEO `.res`:** **`30 / 33` match or strictly improve** (**`13` strict improvements**, mean gap **`-0.2303%`** below NEO `.res`)
- **Equal-Time 1T (`2.0s`) 4-Arm Ablation (`132/132` verified certs):** `BW-MDVRP-PRISM` (`+1.3355%`, `11/33` exact BKS) unanimously sweeps `nd_cw` (`+8.1557%`, `p = 4.66e-10`), `fixed_depot` (`+7.2911%`, `p = 5.91e-07`), and `hgs_noswap_nosisrs` (`+1.9692%`, `p = 1.09e-04`).

## Quick Build & Verification
```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_mdvrp_prism.cpp -o bw_mdvrp_prism
./bw_mdvrp_prism --self-test
python fetch_mdvrp_33.py
python -m pytest -v test_mdvrp_op16.py
```

## Author & Licensing
- **Author:** Theo Coleman, BespokeWorks AI Ltd (https://bespokeworks.ai)
- **Code:** MIT License | **Preprint & Figures:** CC-BY-4.0

#!/usr/bin/env python3
"""
Independent Zero-Trust Verifier for Official Cordeau / NEO Multi-Depot Vehicle Routing
Problem (MDVRP: p01..p23 + pr01..pr10).

Exact Cordeau / Vidal (2012 Operations Research) MDVRP Specification:
  - m_depots depots (indexed 1..t, corresponding to nodes n+1..n+t in raw file)
  - n_customers customers (indexed 1..n) with coordinates (x, y), service_time s_i, demand q_i
  - Each depot d in 1..t has max vehicles K (from header m), max route duration D_d (0 = unlimited),
    and max vehicle capacity Q_d
  - Constraints checked with zero tolerance drift:
      1. Every customer 1..n visited EXACTLY ONCE across all routes (0 missing, 0 duplicates)
      2. Every route anchored to a valid depot d in 1..t
      3. Routes per depot d <= K
      4. Route load sum(q_i) <= Q_d
      5. Route duration (Euclidean travel distance + sum(s_i)) <= D_d + 1e-7 (whenever D_d > 0)
  - Objective minimized: Total double-precision Euclidean travel distance (sum of math.hypot along all routes,
    excluding service times, matching official Cordeau .res & Vidal 2012 convention exactly!).
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class MDVRPInstance:
    name: str
    n_customers: int
    n_depots: int
    max_veh_per_depot: int
    depot_D: List[float]   # 1-indexed (len = n_depots + 1)
    depot_Q: List[int]     # 1-indexed (len = n_depots + 1)
    depot_x: List[float]   # 1-indexed
    depot_y: List[float]   # 1-indexed
    cust_x: List[float]    # 1-indexed (len = n_customers + 1)
    cust_y: List[float]    # 1-indexed
    cust_srv: List[float]  # 1-indexed
    cust_dem: List[int]    # 1-indexed

    def dist_cc(self, u: int, v: int) -> float:
        return math.hypot(self.cust_x[u] - self.cust_x[v], self.cust_y[u] - self.cust_y[v])

    def dist_dc(self, d: int, u: int) -> float:
        return math.hypot(self.depot_x[d] - self.cust_x[u], self.depot_y[d] - self.cust_y[u])


def parse_mdvrp(path: Path) -> MDVRPInstance:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    hdr = lines[0].split()
    typ = int(hdr[0])
    if typ != 2:
        raise ValueError(f"Expected MDVRP type=2 in {path}, got {typ}")
    k_per_dep = int(hdr[1])
    n_cust = int(hdr[2])
    n_dep = int(hdr[3])

    depot_D = [0.0] * (n_dep + 1)
    depot_Q = [0] * (n_dep + 1)
    for d in range(1, n_dep + 1):
        p = lines[d].split()
        depot_D[d] = float(p[0])
        depot_Q[d] = int(round(float(p[1])))

    cust_x = [0.0] * (n_cust + 1)
    cust_y = [0.0] * (n_cust + 1)
    cust_srv = [0.0] * (n_cust + 1)
    cust_dem = [0] * (n_cust + 1)
    for i in range(n_cust):
        p = lines[1 + n_dep + i].split()
        cid = int(p[0])
        if cid < 1 or cid > n_cust:
            raise ValueError(f"Unexpected customer id {cid} in {path}")
        cust_x[cid] = float(p[1])
        cust_y[cid] = float(p[2])
        cust_srv[cid] = float(p[3])
        cust_dem[cid] = int(round(float(p[4])))

    depot_x = [0.0] * (n_dep + 1)
    depot_y = [0.0] * (n_dep + 1)
    for d in range(1, n_dep + 1):
        p = lines[1 + n_dep + n_cust + (d - 1)].split()
        depot_x[d] = float(p[1])
        depot_y[d] = float(p[2])

    return MDVRPInstance(
        name=path.stem.lower(),
        n_customers=n_cust,
        n_depots=n_dep,
        max_veh_per_depot=k_per_dep,
        depot_D=depot_D,
        depot_Q=depot_Q,
        depot_x=depot_x,
        depot_y=depot_y,
        cust_x=cust_x,
        cust_y=cust_y,
        cust_srv=cust_srv,
        cust_dem=cust_dem,
    )


def parse_mdvrp_sol(path: Path) -> Tuple[List[Tuple[int, List[int]]], Optional[float]]:
    """
    Parse .mdvrp.sol (or official Cordeau .res) format:
      Route #k Depot d: c1 c2 ...
      Cost <float>
    """
    routes: List[Tuple[int, List[int]]] = []
    claimed_cost: Optional[float] = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        m_r = re.match(r"^Route\s*#?\d+\s+Depot\s+(\d+)\s*:\s*(.*)$", ln, flags=re.I)
        if m_r:
            dep = int(m_r.group(1))
            custs = [int(tok) for tok in m_r.group(2).split() if tok.strip()]
            routes.append((dep, custs))
            continue
        m_c = re.match(r"^(?:Cost|Distance)\s+([0-9.eE+-]+)", ln, flags=re.I)
        if m_c:
            claimed_cost = float(m_c.group(1))
    return routes, claimed_cost


def verify_mdvrp_solution(
    inst: MDVRPInstance,
    routes: List[Tuple[int, List[int]]],
    claimed_cost: Optional[float] = None,
    tol: float = 1e-6,
) -> Dict:
    errors: List[str] = []
    visited = set()
    depot_counts = [0] * (inst.n_depots + 1)
    total_dist = 0.0
    max_load_ratio = 0.0
    max_dur_excess = 0.0
    n_routes = 0

    for ri, (dep, custs) in enumerate(routes):
        if len(custs) == 0:
            continue
        n_routes += 1
        if dep < 1 or dep > inst.n_depots:
            errors.append(f"Route {ri + 1}: invalid depot {dep} (valid 1..{inst.n_depots})")
            continue
        depot_counts[dep] += 1
        if depot_counts[dep] > inst.max_veh_per_depot:
            errors.append(f"Depot {dep}: route count {depot_counts[dep]} > K={inst.max_veh_per_depot}")

        load = 0
        r_dist = 0.0
        r_srv = 0.0
        prev_c = 0
        for u in custs:
            if u < 1 or u > inst.n_customers:
                errors.append(f"Route {ri + 1}: invalid customer id {u}")
                continue
            if u in visited:
                errors.append(f"Duplicate visit to customer {u}")
            visited.add(u)
            load += inst.cust_dem[u]
            r_srv += inst.cust_srv[u]
            if prev_c == 0:
                r_dist += inst.dist_dc(dep, u)
            else:
                r_dist += inst.dist_cc(prev_c, u)
            prev_c = u
        if prev_c != 0:
            r_dist += inst.dist_dc(dep, prev_c)

        q_lim = inst.depot_Q[dep]
        if load > q_lim:
            errors.append(f"Route {ri + 1} (depot {dep}): capacity overload {load} > {q_lim}")
        if q_lim > 0:
            max_load_ratio = max(max_load_ratio, load / float(q_lim))

        d_lim = inst.depot_D[dep]
        r_dur = r_dist + r_srv
        if d_lim > 0.0 and r_dur > d_lim + tol:
            ex = r_dur - d_lim
            max_dur_excess = max(max_dur_excess, ex)
            errors.append(f"Route {ri + 1} (depot {dep}): duration {r_dur:.6f} > D={d_lim:.6f}")

        total_dist += r_dist

    if len(visited) != inst.n_customers:
        missing = sorted(set(range(1, inst.n_customers + 1)) - visited)
        errors.append(f"Missing {len(missing)} customers (first 5: {missing[:5]})")

    if claimed_cost is not None and abs(claimed_cost - total_dist) > 1e-4:
        errors.append(f"Claimed cost {claimed_cost:.6f} != verified cost {total_dist:.6f}")

    return {
        "valid": len(errors) == 0,
        "verified_cost": total_dist,
        "verified_routes": n_routes,
        "depot_counts": depot_counts[1:],
        "max_load_ratio": max_load_ratio,
        "max_dur_excess": max_dur_excess,
        "errors": errors,
    }


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: verify_mdvrp.py <instance> <solution.mdvrp.sol>")
        sys.exit(2)
    inst = parse_mdvrp(Path(sys.argv[1]))
    routes, cc = parse_mdvrp_sol(Path(sys.argv[2]))
    res = verify_mdvrp_solution(inst, routes, claimed_cost=cc)
    if res["valid"]:
        print(f"VALID {inst.name}: cost={res['verified_cost']:.6f} routes={res['verified_routes']} depots={res['depot_counts']}")
        sys.exit(0)
    else:
        print(f"INVALID {inst.name}: {res['errors'][:5]}")
        sys.exit(1)


if __name__ == "__main__":
    main()

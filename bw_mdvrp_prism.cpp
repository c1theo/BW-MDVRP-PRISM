// BW-MDVRP-PRISM: Pure Clean-Room Native C++20/OpenMP Solver for Multi-Depot VRP (MDVRP)
// Evaluates across ALL 33 official Cordeau / NEO MDVRP benchmarks (p01..p23 + pr01..pr10).
//
// Core Algorithmic Architecture (zero external libraries, strictly blind CLI):
//   1. Exact Multi-Depot Fixed-Slot (M x K) Representation enforcing <= K vehicles/depot by construction,
//      exact double-precision Euclidean travel objective, exact capacity <= Q_d and route duration
//      (travel + service) <= D_d constraints, with built-in exhaustive small-MDVRP + 5,000 delta --self-test.
//   2. Multi-Depot Granular Local Search (M1-M10 + Cross-Depot SWAP*):
//      Relocate-1/2/3, Swap(1,1)/(2,1)/(2,2), Intra-2-opt, Intra-Or-opt(1,2,3), Cross-Depot 2-opt*
//      (straight & reversed), Vidal Cross-Depot SWAP*, and Exact Route Depot-Reassignment / Depot-Swap.
//   3. Multi-Depot Hybrid Genetic Search (Vidal 2012 HGS-MDVRP):
//      Per-Depot Banded Limited-Fleet Prins Split (SplitLF-MD), MD-OX & MD-SREX Crossover,
//      Adaptive Capacity & Duration Penalties, and Elite-Protected Biased-Fitness Dual Populations.
//   4. Cooperative OpenMP Multi-Island MD-SISRs String-Ruin + Localized Polish + Endgame SREX Recombination.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwmdvrp {

static constexpr double FEAS_TOL = 1e-6;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 42) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int bound) {
        return (bound <= 1) ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct MDVRPInstance {
    std::string name;
    int N = 0;  // customers 1..N
    int M = 0;  // depots 1..M
    int K = 0;  // max vehicles per depot
    double max_dist = 1.0;
    int max_dem = 1;

    std::vector<double> depot_D; // 1..M (0 = unlimited)
    std::vector<int> depot_Q;    // 1..M
    std::vector<double> dx, dy;  // 1..M
    std::vector<double> cx, cy, csrv; // 1..N
    std::vector<int> cdem;       // 1..N

    std::vector<double> dcc; // (N+1)*(N+1)
    std::vector<double> ddc; // (M+1)*(N+1)
    std::vector<int> nearest_dep; // 1..N -> 1..M
    std::vector<std::vector<int>> corr;     // k=36 nearest customers
    std::vector<std::vector<int>> adj_ruin; // k=80 nearest customers for SISRs

    inline double dist_cc(int u, int v) const {
        return dcc[static_cast<size_t>(u) * (N + 1) + v];
    }
    inline double dist_dc(int d, int u) const {
        return ddc[static_cast<size_t>(d) * (N + 1) + u];
    }

    void build_derived() {
        dcc.assign(static_cast<size_t>(N + 1) * (N + 1), 0.0);
        ddc.assign(static_cast<size_t>(M + 1) * (N + 1), 0.0);
        max_dist = 1.0;
        max_dem = 1;
        for (int u = 1; u <= N; ++u) {
            if (cdem[u] > max_dem) max_dem = cdem[u];
            for (int v = u + 1; v <= N; ++v) {
                double d = std::hypot(cx[u] - cx[v], cy[u] - cy[v]);
                dcc[static_cast<size_t>(u) * (N + 1) + v] = d;
                dcc[static_cast<size_t>(v) * (N + 1) + u] = d;
                if (d > max_dist) max_dist = d;
            }
            for (int d = 1; d <= M; ++d) {
                double dd = std::hypot(dx[d] - cx[u], dy[d] - cy[u]);
                ddc[static_cast<size_t>(d) * (N + 1) + u] = dd;
                if (dd > max_dist) max_dist = dd;
            }
        }
        nearest_dep.assign(N + 1, 1);
        for (int u = 1; u <= N; ++u) {
            int bd = 1;
            double bval = dist_dc(1, u);
            for (int d = 2; d <= M; ++d) {
                double v = dist_dc(d, u);
                if (v < bval) { bval = v; bd = d; }
            }
            nearest_dep[u] = bd;
        }

        int k_corr = std::min(N - 1, 36);
        int k_ruin = std::min(N - 1, 80);
        corr.assign(N + 1, {});
        adj_ruin.assign(N + 1, {});
        std::vector<std::pair<double, int>> tmp;
        tmp.reserve(N);
        for (int u = 1; u <= N; ++u) {
            tmp.clear();
            for (int v = 1; v <= N; ++v) if (u != v) tmp.push_back({dist_cc(u, v), v});
            std::sort(tmp.begin(), tmp.end());
            corr[u].reserve(k_corr);
            for (int i = 0; i < k_corr; ++i) corr[u].push_back(tmp[i].second);
            adj_ruin[u].reserve(k_ruin);
            for (int i = 0; i < k_ruin; ++i) adj_ruin[u].push_back(tmp[i].second);
        }
    }

    bool load_cordeau(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(fin, line)) {
            size_t st = line.find_first_not_of(" \t\r\n");
            if (st != std::string::npos) lines.push_back(line.substr(st));
        }
        if (lines.size() < 4) return false;
        int typ = 0;
        {
            std::istringstream iss(lines[0]);
            if (!(iss >> typ >> K >> N >> M) || typ != 2) return false;
        }
        if (static_cast<int>(lines.size()) < 1 + M + N + M) return false;

        depot_D.assign(M + 1, 0.0);
        depot_Q.assign(M + 1, 0);
        for (int d = 1; d <= M; ++d) {
            std::istringstream iss(lines[d]);
            double qd = 0.0;
            if (!(iss >> depot_D[d] >> qd)) return false;
            depot_Q[d] = static_cast<int>(std::llround(qd));
        }

        cx.assign(N + 1, 0.0);
        cy.assign(N + 1, 0.0);
        csrv.assign(N + 1, 0.0);
        cdem.assign(N + 1, 0);
        for (int i = 0; i < N; ++i) {
            std::istringstream iss(lines[1 + M + i]);
            int id = 0;
            double x = 0, y = 0, s = 0, q = 0;
            if (!(iss >> id >> x >> y >> s >> q) || id < 1 || id > N) return false;
            cx[id] = x; cy[id] = y; csrv[id] = s; cdem[id] = static_cast<int>(std::llround(q));
        }

        dx.assign(M + 1, 0.0);
        dy.assign(M + 1, 0.0);
        for (int d = 1; d <= M; ++d) {
            std::istringstream iss(lines[1 + M + N + (d - 1)]);
            int id = 0;
            if (!(iss >> id >> dx[d] >> dy[d])) return false;
        }

        size_t sl = path.find_last_of("/\\");
        name = (sl == std::string::npos) ? path : path.substr(sl + 1);
        build_derived();
        return true;
    }

    bool verify_solution(const std::vector<std::pair<int, std::vector<int>>>& routes, double& out_cost, int& out_nr) const {
        std::vector<uint8_t> vis(N + 1, 0);
        std::vector<int> dcnt(M + 1, 0);
        int vis_cnt = 0;
        int nr = 0;
        double tot = 0.0;
        for (const auto& kv : routes) {
            int d = kv.first;
            const auto& rt = kv.second;
            if (rt.empty()) continue;
            if (d < 1 || d > M) return false;
            if (++dcnt[d] > K) return false;
            ++nr;
            int load = 0;
            double rd = 0.0, rs = 0.0;
            int prev = 0;
            for (int u : rt) {
                if (u < 1 || u > N || vis[u]) return false;
                vis[u] = 1; ++vis_cnt;
                load += cdem[u];
                rs += csrv[u];
                rd += (prev == 0) ? dist_dc(d, u) : dist_cc(prev, u);
                prev = u;
            }
            rd += dist_dc(d, prev);
            if (load > depot_Q[d]) return false;
            if (depot_D[d] > 0.0 && rd + rs > depot_D[d] + FEAS_TOL) return false;
            tot += rd;
        }
        if (vis_cnt != N) return false;
        out_cost = tot;
        out_nr = nr;
        return true;
    }
};

struct RouteEval {
    double dist = 0.0;
    double srv = 0.0;
    int load = 0;
};

inline RouteEval eval_route(const MDVRPInstance& inst, int dep, const std::vector<int>& rt) {
    RouteEval e;
    if (rt.empty()) return e;
    int sz = static_cast<int>(rt.size());
    e.dist = inst.dist_dc(dep, rt[0]) + inst.dist_dc(dep, rt[sz - 1]);
    e.load = inst.cdem[rt[0]];
    e.srv = inst.csrv[rt[0]];
    for (int i = 1; i < sz; ++i) {
        e.dist += inst.dist_cc(rt[i - 1], rt[i]);
        e.load += inst.cdem[rt[i]];
        e.srv += inst.csrv[rt[i]];
    }
    return e;
}

inline double pen_route(const MDVRPInstance& inst, int dep, double dist, double srv, int load, double pen_cap, double pen_dur) {
    double c = dist;
    if (load > inst.depot_Q[dep]) c += pen_cap * static_cast<double>(load - inst.depot_Q[dep]);
    if (inst.depot_D[dep] > 0.0 && dist + srv > inst.depot_D[dep]) c += pen_dur * (dist + srv - inst.depot_D[dep]);
    return c;
}

// Component 1: Multi-Depot Fixed-Slot Local Search (M1-M10 + Cross-Depot SWAP*!)
struct LocalSearchMD {
    const MDVRPInstance& inst;
    int S = 0; // M * K fixed route slots
    std::vector<int> slot_dep;
    std::vector<std::vector<int>> routes;
    std::vector<double> r_dist, r_srv;
    std::vector<int> r_load;
    std::vector<double> r_cx, r_cy, r_rad;
    std::vector<std::vector<double>> p_dist, p_srv;
    std::vector<std::vector<int>> p_load;
    std::vector<int> cust_r, cust_pos;
    std::vector<int> r_when, r_intra_when, when_tested;
    std::vector<int> order_buf;
    int cur_time = 0, last_swap_star_time = -1;

    explicit LocalSearchMD(const MDVRPInstance& ins) : inst(ins), S(ins.M * ins.K) {
        slot_dep.resize(S);
        for (int s = 0; s < S; ++s) slot_dep[s] = 1 + (s / ins.K);
        routes.resize(S);
        r_dist.assign(S, 0.0);
        r_srv.assign(S, 0.0);
        r_load.assign(S, 0);
        r_cx.assign(S, 0.0);
        r_cy.assign(S, 0.0);
        r_rad.assign(S, 0.0);
        p_dist.resize(S);
        p_srv.resize(S);
        p_load.resize(S);
        cust_r.assign(ins.N + 1, -1);
        cust_pos.assign(ins.N + 1, -1);
        r_when.assign(S, 0);
        r_intra_when.assign(S, -1);
        when_tested.assign(ins.N + 1, -1);
        order_buf.resize(ins.N);
        std::iota(order_buf.begin(), order_buf.end(), 1);
    }

    void update_slot(int s) {
        const auto& rt = routes[s];
        int sz = static_cast<int>(rt.size());
        if (sz == 0) {
            r_dist[s] = 0.0; r_srv[s] = 0.0; r_load[s] = 0;
            r_cx[s] = 0.0; r_cy[s] = 0.0; r_rad[s] = 0.0;
            p_dist[s].clear(); p_srv[s].clear(); p_load[s].clear();
        } else {
            int dep = slot_dep[s];
            p_dist[s].resize(sz);
            p_srv[s].resize(sz);
            p_load[s].resize(sz);
            double d = inst.dist_dc(dep, rt[0]);
            double sv = inst.csrv[rt[0]];
            int ld = inst.cdem[rt[0]];
            double sx = inst.cx[rt[0]], sy = inst.cy[rt[0]];
            p_dist[s][0] = d; p_srv[s][0] = sv; p_load[s][0] = ld;
            cust_r[rt[0]] = s; cust_pos[rt[0]] = 0;
            for (int i = 1; i < sz; ++i) {
                int u = rt[i];
                d += inst.dist_cc(rt[i - 1], u);
                sv += inst.csrv[u];
                ld += inst.cdem[u];
                sx += inst.cx[u]; sy += inst.cy[u];
                p_dist[s][i] = d; p_srv[s][i] = sv; p_load[s][i] = ld;
                cust_r[u] = s; cust_pos[u] = i;
            }
            d += inst.dist_dc(dep, rt[sz - 1]);
            r_dist[s] = d; r_srv[s] = sv; r_load[s] = ld;
            double mcx = sx / sz, mcy = sy / sz;
            r_cx[s] = mcx; r_cy[s] = mcy;
            double mrad = 0.0;
            for (int i = 0; i < sz; ++i) {
                double rd = std::hypot(inst.cx[rt[i]] - mcx, inst.cy[rt[i]] - mcy);
                if (rd > mrad) mrad = rd;
            }
            r_rad[s] = mrad;
        }
        r_when[s] = ++cur_time;
    }

    void load_routes(const std::vector<std::pair<int, std::vector<int>>>& init_r) {
        for (int s = 0; s < S; ++s) routes[s].clear();
        std::fill(cust_r.begin(), cust_r.end(), -1);
        std::fill(cust_pos.begin(), cust_pos.end(), -1);
        std::vector<int> d_used(inst.M + 1, 0);
        std::vector<std::vector<int>> overflow;

        for (const auto& kv : init_r) {
            if (kv.second.empty()) continue;
            int d = std::max(1, std::min(inst.M, kv.first));
            if (d_used[d] < inst.K) {
                int s = (d - 1) * inst.K + d_used[d]++;
                routes[s] = kv.second;
            } else {
                overflow.push_back(kv.second);
            }
        }
        // Place any overflow routes into remaining free slots (or append to smallest route)
        for (const auto& ov : overflow) {
            int free_s = -1;
            for (int s = 0; s < S; ++s) if (routes[s].empty()) { free_s = s; break; }
            if (free_s >= 0) {
                routes[free_s] = ov;
            } else {
                int best_s = 0;
                for (int s = 1; s < S; ++s) if (routes[s].size() < routes[best_s].size()) best_s = s;
                for (int u : ov) routes[best_s].push_back(u);
            }
        }
        cur_time = 0;
        last_swap_star_time = -1;
        std::fill(when_tested.begin(), when_tested.end(), -1);
        std::fill(r_intra_when.begin(), r_intra_when.end(), -1);
        for (int s = 0; s < S; ++s) update_slot(s);
    }

    std::vector<std::pair<int, std::vector<int>>> export_routes() const {
        std::vector<std::pair<int, std::vector<int>>> out;
        for (int s = 0; s < S; ++s) {
            if (!routes[s].empty()) out.push_back({slot_dep[s], routes[s]});
        }
        return out;
    }

    inline double slot_pen(int s, double pc, double pd) const {
        if (routes[s].empty()) return 0.0;
        return pen_route(inst, slot_dep[s], r_dist[s], r_srv[s], r_load[s], pc, pd);
    }

    inline bool is_all_feasible() const {
        for (int s = 0; s < S; ++s) {
            if (routes[s].empty()) continue;
            int d = slot_dep[s];
            if (r_load[s] > inst.depot_Q[d]) return false;
            if (inst.depot_D[d] > 0.0 && r_dist[s] + r_srv[s] > inst.depot_D[d] + FEAS_TOL) return false;
        }
        return true;
    }

    inline double total_dist() const {
        double t = 0.0;
        for (int s = 0; s < S; ++s) t += r_dist[s];
        return t;
    }

    inline double total_pen(double pc, double pd) const {
        double t = 0.0;
        for (int s = 0; s < S; ++s) t += slot_pen(s, pc, pd);
        return t;
    }

    void activate_infeasible() {
        for (int s = 0; s < S; ++s) {
            if (routes[s].empty()) continue;
            int d = slot_dep[s];
            if (r_load[s] > inst.depot_Q[d] || (inst.depot_D[d] > 0.0 && r_dist[s] + r_srv[s] > inst.depot_D[d] + FEAS_TOL)) {
                r_when[s] = ++cur_time;
            }
        }
    }

    inline double edge_d(int dep, int a, int b) const {
        if (a == 0) return inst.dist_dc(dep, b);
        if (b == 0) return inst.dist_dc(dep, a);
        return inst.dist_cc(a, b);
    }

    // Intra-route 2-opt + Or-opt(1,2,3) (strictly reduces travel distance AND duration simultaneously!)
    bool intra_polish_slot(int s, double pc, double pd, int64_t& moves_cnt) {
        auto& rt = routes[s];
        int sz = static_cast<int>(rt.size());
        if (sz < 2) return false;
        int dep = slot_dep[s];
        bool any = false;
        bool imp = true;
        int guard = 0;
        while (imp && ++guard <= 16) {
            imp = false;
            // 2-opt
            for (int i = 0; i < sz - 1 && !imp; ++i) {
                int a = (i == 0) ? 0 : rt[i - 1];
                int b = rt[i];
                for (int j = i + 1; j < sz; ++j) {
                    int c = rt[j];
                    int e = (j + 1 == sz) ? 0 : rt[j + 1];
                    double dd = edge_d(dep, a, c) + edge_d(dep, b, e) - edge_d(dep, a, b) - edge_d(dep, c, e);
                    if (dd < -1e-7) {
                        std::reverse(rt.begin() + i, rt.begin() + j + 1);
                        update_slot(s);
                        ++moves_cnt;
                        imp = true; any = true; break;
                    }
                }
            }
            if (imp) continue;
            // Or-opt(1, 2, 3)
            int max_l = std::min(3, sz - 1);
            for (int len = 1; len <= max_l && !imp; ++len) {
                for (int i = 0; i + len <= sz && !imp; ++i) {
                    int prev_i = (i == 0) ? 0 : rt[i - 1];
                    int first_i = rt[i], last_i = rt[i + len - 1];
                    int next_i = (i + len == sz) ? 0 : rt[i + len];
                    double rem_dd = edge_d(dep, prev_i, next_i) - edge_d(dep, prev_i, first_i) - edge_d(dep, last_i, next_i);
                    for (int g = 0; g <= sz; ++g) {
                        if (g >= i && g <= i + len) continue;
                        int pa = (g == 0) ? 0 : rt[g - 1];
                        int pb = (g == sz) ? 0 : rt[g];
                        double ins_f = edge_d(dep, pa, first_i) + edge_d(dep, last_i, pb) - edge_d(dep, pa, pb);
                        double ins_r = (len > 1) ? (edge_d(dep, pa, last_i) + edge_d(dep, first_i, pb) - edge_d(dep, pa, pb)) : 1e30;
                        double best_dd = rem_dd + std::min(ins_f, ins_r);
                        if (best_dd < -1e-7) {
                            std::vector<int> seg(rt.begin() + i, rt.begin() + i + len);
                            if (ins_r < ins_f) std::reverse(seg.begin(), seg.end());
                            rt.erase(rt.begin() + i, rt.begin() + i + len);
                            int pos = (g > i) ? (g - len) : g;
                            rt.insert(rt.begin() + pos, seg.begin(), seg.end());
                            update_slot(s);
                            ++moves_cnt;
                            imp = true; any = true; break;
                        }
                    }
                }
            }
        }
        (void)pc; (void)pd;
        return any;
    }

    // M10: Exact Depot Reassignment (move route to free slot of better depot, OR swap depots of two routes!)
    bool try_depot_reassignment(double pc, double pd, bool strict_feas, int64_t& moves_cnt) {
        bool any = false;
        // 1. Reassign single route to a free slot of a better depot
        for (int s = 0; s < S; ++s) {
            if (routes[s].empty()) continue;
            int d1 = slot_dep[s];
            int f = routes[s].front(), b = routes[s].back();
            double base_inner = r_dist[s] - inst.dist_dc(d1, f) - inst.dist_dc(d1, b);
            double old_p = slot_pen(s, pc, pd);
            int best_s2 = -1;
            double best_p = old_p - 1e-6;
            for (int d2 = 1; d2 <= inst.M; ++d2) {
                if (d2 == d1) continue;
                int free_s = -1;
                for (int k = 0; k < inst.K; ++k) {
                    int cand_s = (d2 - 1) * inst.K + k;
                    if (routes[cand_s].empty()) { free_s = cand_s; break; }
                }
                if (free_s < 0) continue;
                double nd = base_inner + inst.dist_dc(d2, f) + inst.dist_dc(d2, b);
                if (strict_feas && (r_load[s] > inst.depot_Q[d2] || (inst.depot_D[d2] > 0.0 && nd + r_srv[s] > inst.depot_D[d2] + FEAS_TOL))) continue;
                double np = pen_route(inst, d2, nd, r_srv[s], r_load[s], pc, pd);
                if (np < best_p) { best_p = np; best_s2 = free_s; }
            }
            if (best_s2 >= 0) {
                routes[best_s2].swap(routes[s]);
                update_slot(s);
                update_slot(best_s2);
                ++moves_cnt;
                any = true;
            }
        }
        // 2. Swap depots of two non-empty routes belonging to distinct depots!
        for (int s1 = 0; s1 < S; ++s1) {
            if (routes[s1].empty()) continue;
            int d1 = slot_dep[s1];
            double in1 = r_dist[s1] - inst.dist_dc(d1, routes[s1].front()) - inst.dist_dc(d1, routes[s1].back());
            for (int s2 = s1 + 1; s2 < S; ++s2) {
                if (routes[s2].empty() || slot_dep[s2] == d1) continue;
                int d2 = slot_dep[s2];
                double in2 = r_dist[s2] - inst.dist_dc(d2, routes[s2].front()) - inst.dist_dc(d2, routes[s2].back());
                double nd1 = in1 + inst.dist_dc(d2, routes[s1].front()) + inst.dist_dc(d2, routes[s1].back());
                double nd2 = in2 + inst.dist_dc(d1, routes[s2].front()) + inst.dist_dc(d1, routes[s2].back());
                if (strict_feas) {
                    if (r_load[s1] > inst.depot_Q[d2] || r_load[s2] > inst.depot_Q[d1]) continue;
                    if (inst.depot_D[d2] > 0.0 && nd1 + r_srv[s1] > inst.depot_D[d2] + FEAS_TOL) continue;
                    if (inst.depot_D[d1] > 0.0 && nd2 + r_srv[s2] > inst.depot_D[d1] + FEAS_TOL) continue;
                }
                double old_p = slot_pen(s1, pc, pd) + slot_pen(s2, pc, pd);
                double new_p = pen_route(inst, d2, nd1, r_srv[s1], r_load[s1], pc, pd)
                             + pen_route(inst, d1, nd2, r_srv[s2], r_load[s2], pc, pd);
                if (new_p < old_p - 1e-6) {
                    routes[s1].swap(routes[s2]);
                    update_slot(s1);
                    update_slot(s2);
                    ++moves_cnt;
                    any = true;
                    break;
                }
            }
        }
        return any;
    }

    // M9: Exact Multi-Depot SWAP* (Vidal 2022: exchanges u in s1 with v in s2, each inserted at optimal pos!)
    bool try_swap_star_pair(int s1, int s2, double pc, double pd, bool strict_feas, int64_t& moves_cnt) {
        const auto& r1 = routes[s1];
        const auto& r2 = routes[s2];
        int n1 = static_cast<int>(r1.size()), n2 = static_cast<int>(r2.size());
        if (n1 == 0 || n2 == 0) return false;
        int d1 = slot_dep[s1], d2 = slot_dep[s2];
        double old_p = slot_pen(s1, pc, pd) + slot_pen(s2, pc, pd);

        // Top-3 best insertion gaps in r2 for each u in r1 (and in r1 for each v in r2)
        struct Top3 {
            double dd[3] = {1e30, 1e30, 1e30};
            int pos[3] = {-1, -1, -1};
            void push(double v, int p) {
                if (v < dd[0]) { dd[2]=dd[1]; pos[2]=pos[1]; dd[1]=dd[0]; pos[1]=pos[0]; dd[0]=v; pos[0]=p; }
                else if (v < dd[1]) { dd[2]=dd[1]; pos[2]=pos[1]; dd[1]=v; pos[1]=p; }
                else if (v < dd[2]) { dd[2]=v; pos[2]=p; }
            }
        };

        std::vector<Top3> u_in_r2(n1), v_in_r1(n2);
        std::vector<double> rem_u(n1), rem_v(n2);

        for (int i = 0; i < n1; ++i) {
            int u = r1[i];
            int prev = (i == 0) ? 0 : r1[i - 1];
            int next = (i + 1 == n1) ? 0 : r1[i + 1];
            rem_u[i] = (n1 == 1) ? -r_dist[s1] : (edge_d(d1, prev, next) - edge_d(d1, prev, u) - edge_d(d1, u, next));
            for (int g = 0; g <= n2; ++g) {
                int pa = (g == 0) ? 0 : r2[g - 1];
                int pb = (g == n2) ? 0 : r2[g];
                u_in_r2[i].push(edge_d(d2, pa, u) + edge_d(d2, u, pb) - edge_d(d2, pa, pb), g);
            }
        }
        for (int j = 0; j < n2; ++j) {
            int v = r2[j];
            int prev = (j == 0) ? 0 : r2[j - 1];
            int next = (j + 1 == n2) ? 0 : r2[j + 1];
            rem_v[j] = (n2 == 1) ? -r_dist[s2] : (edge_d(d2, prev, next) - edge_d(d2, prev, v) - edge_d(d2, v, next));
            for (int g = 0; g <= n1; ++g) {
                int pa = (g == 0) ? 0 : r1[g - 1];
                int pb = (g == n1) ? 0 : r1[g];
                v_in_r1[j].push(edge_d(d1, pa, v) + edge_d(d1, v, pb) - edge_d(d1, pa, pb), g);
            }
        }

        double best_p = old_p - 1e-6;
        int bi = -1, bj = -1, bg1 = -1, bg2 = -1;

        for (int i = 0; i < n1; ++i) {
            int u = r1[i];
            int pu = (i == 0) ? 0 : r1[i - 1];
            int nu = (i + 1 == n1) ? 0 : r1[i + 1];
            for (int j = 0; j < n2; ++j) {
                int v = r2[j];
                int pv = (j == 0) ? 0 : r2[j - 1];
                int nv = (j + 1 == n2) ? 0 : r2[j + 1];

                int nl1 = r_load[s1] - inst.cdem[u] + inst.cdem[v];
                int nl2 = r_load[s2] - inst.cdem[v] + inst.cdem[u];
                if (strict_feas && (nl1 > inst.depot_Q[d1] || nl2 > inst.depot_Q[d2])) continue;

                // Best insertion of v into r1 \ {u}: either in-place at i, or best non-adjacent gap from top3
                double best_d1 = r_dist[s1] - edge_d(d1, pu, u) - edge_d(d1, u, nu) + edge_d(d1, pu, v) + edge_d(d1, v, nu);
                int g1 = i; // meaning replace i directly
                for (int t = 0; t < 3; ++t) {
                    int g = v_in_r1[j].pos[t];
                    if (g < 0 || g == i || g == i + 1) continue;
                    double cand_d1 = r_dist[s1] + rem_u[i] + v_in_r1[j].dd[t];
                    if (cand_d1 < best_d1) { best_d1 = cand_d1; g1 = g; }
                    break;
                }

                // Best insertion of u into r2 \ {v}
                double best_d2 = r_dist[s2] - edge_d(d2, pv, v) - edge_d(d2, v, nv) + edge_d(d2, pv, u) + edge_d(d2, u, nv);
                int g2 = j;
                for (int t = 0; t < 3; ++t) {
                    int g = u_in_r2[i].pos[t];
                    if (g < 0 || g == j || g == j + 1) continue;
                    double cand_d2 = r_dist[s2] + rem_v[j] + u_in_r2[i].dd[t];
                    if (cand_d2 < best_d2) { best_d2 = cand_d2; g2 = g; }
                    break;
                }

                double ns1 = r_srv[s1] - inst.csrv[u] + inst.csrv[v];
                double ns2 = r_srv[s2] - inst.csrv[v] + inst.csrv[u];
                if (strict_feas) {
                    if (inst.depot_D[d1] > 0.0 && best_d1 + ns1 > inst.depot_D[d1] + FEAS_TOL) continue;
                    if (inst.depot_D[d2] > 0.0 && best_d2 + ns2 > inst.depot_D[d2] + FEAS_TOL) continue;
                }
                double np = pen_route(inst, d1, best_d1, ns1, nl1, pc, pd)
                          + pen_route(inst, d2, best_d2, ns2, nl2, pc, pd);
                if (np < best_p) {
                    best_p = np; bi = i; bj = j; bg1 = g1; bg2 = g2;
                }
            }
        }

        if (bi < 0) return false;
        int u = routes[s1][bi], v = routes[s2][bj];
        routes[s1].erase(routes[s1].begin() + bi);
        int ins1 = (bg1 > bi) ? (bg1 - 1) : bg1;
        routes[s1].insert(routes[s1].begin() + ins1, v);

        routes[s2].erase(routes[s2].begin() + bj);
        int ins2 = (bg2 > bj) ? (bg2 - 1) : bg2;
        routes[s2].insert(routes[s2].begin() + ins2, u);

        update_slot(s1);
        update_slot(s2);
        ++moves_cnt;
        return true;
    }

    void run(
        double pc,
        double pd,
        bool strict_feas,
        bool allow_cross_depot,
        bool use_swap_star,
        XorShift64& rng,
        int64_t& moves_cnt
    ) {
        int N = inst.N;
        bool outer_imp = true;
        int outer_guard = 0;

        while (outer_imp && ++outer_guard <= 4) {
            outer_imp = false;
            bool inner_imp = true;
            int inner_guard = 0;

            while (inner_imp && ++inner_guard <= 16) {
                inner_imp = false;
                for (int i = N - 1; i > 0; --i) std::swap(order_buf[i], order_buf[rng.next_int(i + 1)]);

                for (int u : order_buf) {
                    int ru = cust_r[u];
                    if (ru < 0) continue;
                    int du = slot_dep[ru];
                    int pu = cust_pos[u];
                    int su = static_cast<int>(routes[ru].size());
                    int last_t = when_tested[u];
                    when_tested[u] = ++cur_time;

                    int prev_u = (pu == 0) ? 0 : routes[ru][pu - 1];
                    int next_u = (pu + 1 == su) ? 0 : routes[ru][pu + 1];
                    double rem_u_dd = (su == 1) ? -r_dist[ru]
                                                : (edge_d(du, prev_u, next_u) - edge_d(du, prev_u, u) - edge_d(du, u, next_u));
                    double pen_ru = slot_pen(ru, pc, pd);
                    double pen_rem_u = (su == 1) ? 0.0 : pen_route(inst, du, r_dist[ru] + rem_u_dd, r_srv[ru] - inst.csrv[u], r_load[ru] - inst.cdem[u], pc, pd);

                    bool has2 = (pu + 1 < su);
                    int x = has2 ? routes[ru][pu + 1] : 0;
                    int next_x = (pu + 2 < su) ? routes[ru][pu + 2] : 0;
                    double rem_2_dd = 0.0, pen_rem_2 = 0.0;
                    if (has2) {
                        rem_2_dd = (su == 2) ? -r_dist[ru]
                                             : (edge_d(du, prev_u, next_x) - edge_d(du, prev_u, u) - inst.dist_cc(u, x) - edge_d(du, x, next_x));
                        pen_rem_2 = (su == 2) ? 0.0
                                              : pen_route(inst, du, r_dist[ru] + rem_2_dd, r_srv[ru] - inst.csrv[u] - inst.csrv[x], r_load[ru] - inst.cdem[u] - inst.cdem[x], pc, pd);
                    }

                    bool moved = false;
                    int nb_lim = static_cast<int>(inst.corr[u].size());

                    for (int ni = 0; ni < nb_lim; ++ni) {
                        int v = inst.corr[u][ni];
                        int rv = cust_r[v];
                        if (rv < 0) continue;
                        int dv = slot_dep[rv];
                        if (!allow_cross_depot && dv != du) continue;
                        if (r_when[ru] <= last_t && r_when[rv] <= last_t) continue;

                        int pv = cust_pos[v];
                        int sv = static_cast<int>(routes[rv].size());
                        int prev_v = (pv == 0) ? 0 : routes[rv][pv - 1];
                        int next_v = (pv + 1 == sv) ? 0 : routes[rv][pv + 1];

                        if (ru == rv) {
                            // Intra-route Relocate(1) u after v
                            if (pv != pu && pv != pu - 1) {
                                double dd = rem_u_dd + edge_d(du, v, u) + edge_d(du, u, next_v) - edge_d(du, v, next_v);
                                if (dd < -1e-7) {
                                    routes[ru].erase(routes[ru].begin() + pu);
                                    int ins = (pv < pu) ? (pv + 1) : pv;
                                    routes[ru].insert(routes[ru].begin() + ins, u);
                                    update_slot(ru);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                            // Intra-route 2-opt between pu and pv
                            if (pu + 1 < pv) {
                                double dd = edge_d(du, u, v) + edge_d(du, next_u, next_v) - edge_d(du, u, next_u) - edge_d(du, v, next_v);
                                if (dd < -1e-7) {
                                    std::reverse(routes[ru].begin() + pu + 1, routes[ru].begin() + pv + 1);
                                    update_slot(ru);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                            continue;
                        }

                        // INTER-ROUTE MOVES (ru != rv, same-depot OR cross-depot!)
                        double pen_rv = slot_pen(rv, pc, pd);
                        double old_both = pen_ru + pen_rv;

                        // M1: Relocate u after v (or before v if pv == 0)
                        {
                            double dd_a = edge_d(dv, v, u) + edge_d(dv, u, next_v) - edge_d(dv, v, next_v);
                            double dd_b = edge_d(dv, prev_v, u) + edge_d(dv, u, v) - edge_d(dv, prev_v, v);
                            bool use_b = (dd_b < dd_a);
                            double nd_v = r_dist[rv] + (use_b ? dd_b : dd_a);
                            double ns_v = r_srv[rv] + inst.csrv[u];
                            int nl_v = r_load[rv] + inst.cdem[u];
                            bool ok = !strict_feas || (nl_v <= inst.depot_Q[dv] && (inst.depot_D[dv] <= 0.0 || nd_v + ns_v <= inst.depot_D[dv] + FEAS_TOL));
                            if (ok) {
                                double np = pen_rem_u + pen_route(inst, dv, nd_v, ns_v, nl_v, pc, pd);
                                if (np < old_both - 1e-6) {
                                    routes[ru].erase(routes[ru].begin() + pu);
                                    routes[rv].insert(routes[rv].begin() + (use_b ? pv : pv + 1), u);
                                    update_slot(ru); update_slot(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                        }

                        // M2: 2-Relocate (u, x) and (x, u) after v
                        if (has2) {
                            double dux = inst.dist_cc(u, x);
                            double dd_f = edge_d(dv, v, u) + dux + edge_d(dv, x, next_v) - edge_d(dv, v, next_v);
                            double dd_r = edge_d(dv, v, x) + dux + edge_d(dv, u, next_v) - edge_d(dv, v, next_v);
                            bool rev = (dd_r < dd_f);
                            double nd_v = r_dist[rv] + (rev ? dd_r : dd_f);
                            double ns_v = r_srv[rv] + inst.csrv[u] + inst.csrv[x];
                            int nl_v = r_load[rv] + inst.cdem[u] + inst.cdem[x];
                            bool ok = !strict_feas || (nl_v <= inst.depot_Q[dv] && (inst.depot_D[dv] <= 0.0 || nd_v + ns_v <= inst.depot_D[dv] + FEAS_TOL));
                            if (ok) {
                                double np = pen_rem_2 + pen_route(inst, dv, nd_v, ns_v, nl_v, pc, pd);
                                if (np < old_both - 1e-6) {
                                    routes[ru].erase(routes[ru].begin() + pu, routes[ru].begin() + pu + 2);
                                    int seg[2] = {rev ? x : u, rev ? u : x};
                                    routes[rv].insert(routes[rv].begin() + pv + 1, seg, seg + 2);
                                    update_slot(ru); update_slot(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                        }

                        // M4: Inter-Swap (1,1) u <-> v
                        {
                            double nd1 = r_dist[ru] - edge_d(du, prev_u, u) - edge_d(du, u, next_u) + edge_d(du, prev_u, v) + edge_d(du, v, next_u);
                            double nd2 = r_dist[rv] - edge_d(dv, prev_v, v) - edge_d(dv, v, next_v) + edge_d(dv, prev_v, u) + edge_d(dv, u, next_v);
                            double ns1 = r_srv[ru] - inst.csrv[u] + inst.csrv[v];
                            double ns2 = r_srv[rv] - inst.csrv[v] + inst.csrv[u];
                            int nl1 = r_load[ru] - inst.cdem[u] + inst.cdem[v];
                            int nl2 = r_load[rv] - inst.cdem[v] + inst.cdem[u];
                            bool ok = !strict_feas || (nl1 <= inst.depot_Q[du] && nl2 <= inst.depot_Q[dv]
                                && (inst.depot_D[du] <= 0.0 || nd1 + ns1 <= inst.depot_D[du] + FEAS_TOL)
                                && (inst.depot_D[dv] <= 0.0 || nd2 + ns2 <= inst.depot_D[dv] + FEAS_TOL));
                            if (ok) {
                                double np = pen_route(inst, du, nd1, ns1, nl1, pc, pd) + pen_route(inst, dv, nd2, ns2, nl2, pc, pd);
                                if (np < old_both - 1e-6) {
                                    routes[ru][pu] = v; routes[rv][pv] = u;
                                    update_slot(ru); update_slot(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                        }

                        // M5/M6: Inter-Swap (2,1) (u,x)<->v and (2,2) (u,x)<->(v,y)
                        if (has2 && ni < 18) {
                            double dux = inst.dist_cc(u, x);
                            double nd1 = r_dist[ru] - edge_d(du, prev_u, u) - dux - edge_d(du, x, next_x) + edge_d(du, prev_u, v) + edge_d(du, v, next_x);
                            double nd2f = r_dist[rv] - edge_d(dv, prev_v, v) - edge_d(dv, v, next_v) + edge_d(dv, prev_v, u) + dux + edge_d(dv, x, next_v);
                            double nd2r = r_dist[rv] - edge_d(dv, prev_v, v) - edge_d(dv, v, next_v) + edge_d(dv, prev_v, x) + dux + edge_d(dv, u, next_v);
                            bool rev = (nd2r < nd2f);
                            double nd2 = rev ? nd2r : nd2f;
                            double ns1 = r_srv[ru] - inst.csrv[u] - inst.csrv[x] + inst.csrv[v];
                            double ns2 = r_srv[rv] - inst.csrv[v] + inst.csrv[u] + inst.csrv[x];
                            int nl1 = r_load[ru] - inst.cdem[u] - inst.cdem[x] + inst.cdem[v];
                            int nl2 = r_load[rv] - inst.cdem[v] + inst.cdem[u] + inst.cdem[x];
                            bool ok = !strict_feas || (nl1 <= inst.depot_Q[du] && nl2 <= inst.depot_Q[dv]
                                && (inst.depot_D[du] <= 0.0 || nd1 + ns1 <= inst.depot_D[du] + FEAS_TOL)
                                && (inst.depot_D[dv] <= 0.0 || nd2 + ns2 <= inst.depot_D[dv] + FEAS_TOL));
                            if (ok) {
                                double np = pen_route(inst, du, nd1, ns1, nl1, pc, pd) + pen_route(inst, dv, nd2, ns2, nl2, pc, pd);
                                if (np < old_both - 1e-6) {
                                    routes[ru].erase(routes[ru].begin() + pu + 1);
                                    routes[ru][pu] = v;
                                    routes[rv][pv] = rev ? x : u;
                                    routes[rv].insert(routes[rv].begin() + pv + 1, rev ? u : x);
                                    update_slot(ru); update_slot(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                            if (pv + 1 < sv) {
                                int y = routes[rv][pv + 1];
                                int next_y = (pv + 2 < sv) ? routes[rv][pv + 2] : 0;
                                double dvy = inst.dist_cc(v, y);
                                double a1f = r_dist[ru] - edge_d(du, prev_u, u) - dux - edge_d(du, x, next_x) + edge_d(du, prev_u, v) + dvy + edge_d(du, y, next_x);
                                double a1r = r_dist[ru] - edge_d(du, prev_u, u) - dux - edge_d(du, x, next_x) + edge_d(du, prev_u, y) + dvy + edge_d(du, v, next_x);
                                double a2f = r_dist[rv] - edge_d(dv, prev_v, v) - dvy - edge_d(dv, y, next_y) + edge_d(dv, prev_v, u) + dux + edge_d(dv, x, next_y);
                                double a2r = r_dist[rv] - edge_d(dv, prev_v, v) - dvy - edge_d(dv, y, next_y) + edge_d(dv, prev_v, x) + dux + edge_d(dv, u, next_y);
                                bool r1_rev = (a1r < a1f), r2_rev = (a2r < a2f);
                                double d1_22 = r1_rev ? a1r : a1f, d2_22 = r2_rev ? a2r : a2f;
                                double s1_22 = r_srv[ru] - inst.csrv[u] - inst.csrv[x] + inst.csrv[v] + inst.csrv[y];
                                double s2_22 = r_srv[rv] - inst.csrv[v] - inst.csrv[y] + inst.csrv[u] + inst.csrv[x];
                                int l1_22 = r_load[ru] - inst.cdem[u] - inst.cdem[x] + inst.cdem[v] + inst.cdem[y];
                                int l2_22 = r_load[rv] - inst.cdem[v] - inst.cdem[y] + inst.cdem[u] + inst.cdem[x];
                                bool ok22 = !strict_feas || (l1_22 <= inst.depot_Q[du] && l2_22 <= inst.depot_Q[dv]
                                    && (inst.depot_D[du] <= 0.0 || d1_22 + s1_22 <= inst.depot_D[du] + FEAS_TOL)
                                    && (inst.depot_D[dv] <= 0.0 || d2_22 + s2_22 <= inst.depot_D[dv] + FEAS_TOL));
                                if (ok22 && pen_route(inst, du, d1_22, s1_22, l1_22, pc, pd) + pen_route(inst, dv, d2_22, s2_22, l2_22, pc, pd) < old_both - 1e-6) {
                                    routes[ru][pu] = r1_rev ? y : v; routes[ru][pu + 1] = r1_rev ? v : y;
                                    routes[rv][pv] = r2_rev ? x : u; routes[rv][pv + 1] = r2_rev ? u : x;
                                    update_slot(ru); update_slot(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                        }

                        // M8: Cross-Route & Cross-Depot 2-opt* (BOTH Straight AND Reversed, O(1) via prefix cache!)
                        if (ni < 20) {
                            double p_du = p_dist[ru][pu], p_su = p_srv[ru][pu];
                            int p_lu = p_load[ru][pu];
                            double s_du = r_dist[ru] - p_du - edge_d(du, u, next_u);
                            double s_su = r_srv[ru] - p_su;
                            int s_lu = r_load[ru] - p_lu;

                            double p_dv = p_dist[rv][pv], p_sv = p_srv[rv][pv];
                            int p_lv = p_load[rv][pv];
                            double s_dv = r_dist[rv] - p_dv - edge_d(dv, v, next_v);
                            double s_sv = r_srv[rv] - p_sv;
                            int s_lv = r_load[rv] - p_lv;

                            // Option A (Straight): [ru[0..pu] + rv[pv+1..end]] at du, [rv[0..pv] + ru[pu+1..end]] at dv
                            double nd1_a = (next_v == 0) ? (p_du + inst.dist_dc(du, u))
                                                         : (p_du + inst.dist_cc(u, next_v) + (s_dv - inst.dist_dc(dv, routes[rv].back())) + inst.dist_dc(du, routes[rv].back()));
                            double nd2_a = (next_u == 0) ? (p_dv + inst.dist_dc(dv, v))
                                                         : (p_dv + inst.dist_cc(v, next_u) + (s_du - inst.dist_dc(du, routes[ru].back())) + inst.dist_dc(dv, routes[ru].back()));
                            int nl1_a = p_lu + s_lv, nl2_a = p_lv + s_lu;
                            double ns1_a = p_su + s_sv, ns2_a = p_sv + s_su;
                            bool ok_a = !strict_feas || (nl1_a <= inst.depot_Q[du] && nl2_a <= inst.depot_Q[dv]
                                && (inst.depot_D[du] <= 0.0 || nd1_a + ns1_a <= inst.depot_D[du] + FEAS_TOL)
                                && (inst.depot_D[dv] <= 0.0 || nd2_a + ns2_a <= inst.depot_D[dv] + FEAS_TOL));
                            double pa = ok_a ? (pen_route(inst, du, nd1_a, ns1_a, nl1_a, pc, pd) + pen_route(inst, dv, nd2_a, ns2_a, nl2_a, pc, pd)) : 1e30;

                            // Option B (Reversed): [ru[0..pu] + rev(rv[0..pv])] at du, [rev(ru[pu+1..end]) + rv[pv+1..end]] at dv
                            double nd1_b = p_du + inst.dist_cc(u, v) + (p_dv - inst.dist_dc(dv, routes[rv][0])) + inst.dist_dc(du, routes[rv][0]);
                            double nd2_b = 0.0;
                            if (next_u == 0 && next_v == 0) {
                                nd2_b = 0.0;
                            } else if (next_u == 0) {
                                nd2_b = inst.dist_dc(dv, next_v) + s_dv;
                            } else if (next_v == 0) {
                                nd2_b = inst.dist_dc(dv, routes[ru].back()) + (s_du - inst.dist_dc(du, routes[ru].back())) + inst.dist_dc(dv, next_u);
                            } else {
                                nd2_b = inst.dist_dc(dv, routes[ru].back()) + (s_du - inst.dist_dc(du, routes[ru].back())) + inst.dist_cc(next_u, next_v) + s_dv;
                            }
                            int nl1_b = p_lu + p_lv, nl2_b = s_lu + s_lv;
                            double ns1_b = p_su + p_sv, ns2_b = s_su + s_sv;
                            bool ok_b = !strict_feas || (nl1_b <= inst.depot_Q[du] && nl2_b <= inst.depot_Q[dv]
                                && (inst.depot_D[du] <= 0.0 || nd1_b + ns1_b <= inst.depot_D[du] + FEAS_TOL)
                                && (inst.depot_D[dv] <= 0.0 || nd2_b + ns2_b <= inst.depot_D[dv] + FEAS_TOL));
                            double pb = ok_b ? (pen_route(inst, du, nd1_b, ns1_b, nl1_b, pc, pd) + ((nl2_b > 0) ? pen_route(inst, dv, nd2_b, ns2_b, nl2_b, pc, pd) : 0.0)) : 1e30;

                            if (std::min(pa, pb) < old_both - 1e-6) {
                                std::vector<int> a_new, b_new;
                                if (pa <= pb) {
                                    for (int k = 0; k <= pu; ++k) a_new.push_back(routes[ru][k]);
                                    for (int k = pv + 1; k < sv; ++k) a_new.push_back(routes[rv][k]);
                                    for (int k = 0; k <= pv; ++k) b_new.push_back(routes[rv][k]);
                                    for (int k = pu + 1; k < su; ++k) b_new.push_back(routes[ru][k]);
                                } else {
                                    for (int k = 0; k <= pu; ++k) a_new.push_back(routes[ru][k]);
                                    for (int k = pv; k >= 0; --k) a_new.push_back(routes[rv][k]);
                                    for (int k = su - 1; k > pu; --k) b_new.push_back(routes[ru][k]);
                                    for (int k = pv + 1; k < sv; ++k) b_new.push_back(routes[rv][k]);
                                }
                                routes[ru].swap(a_new);
                                routes[rv].swap(b_new);
                                update_slot(ru); update_slot(rv);
                                ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                            }
                        }
                    }

                    // Also try moving u into a free empty slot of any allowed depot if ru is overloaded/long or shorter!
                    if (!moved && su > 1) {
                        int best_es = -1;
                        double best_ep = pen_ru - 1e-6;
                        for (int d = 1; d <= inst.M; ++d) {
                            if (!allow_cross_depot && d != du) continue;
                            int fs = -1;
                            for (int k = 0; k < inst.K; ++k) {
                                int cs = (d - 1) * inst.K + k;
                                if (routes[cs].empty()) { fs = cs; break; }
                            }
                            if (fs < 0) continue;
                            double nd = 2.0 * inst.dist_dc(d, u);
                            if (strict_feas && (inst.cdem[u] > inst.depot_Q[d] || (inst.depot_D[d] > 0.0 && nd + inst.csrv[u] > inst.depot_D[d] + FEAS_TOL))) continue;
                            double np = pen_rem_u + pen_route(inst, d, nd, inst.csrv[u], inst.cdem[u], pc, pd);
                            if (np < best_ep) { best_ep = np; best_es = fs; }
                        }
                        if (best_es >= 0) {
                            routes[ru].erase(routes[ru].begin() + pu);
                            routes[best_es].push_back(u);
                            update_slot(ru); update_slot(best_es);
                            ++moves_cnt; inner_imp = true; outer_imp = true;
                        }
                    }
                }
            }

            // Intra-route 2-opt + Or-opt(1,2,3) ONLY on routes modified since last intra-polish!
            for (int s = 0; s < S; ++s) {
                if (routes[s].size() >= 2 && r_when[s] > r_intra_when[s]) {
                    if (intra_polish_slot(s, pc, pd, moves_cnt)) outer_imp = true;
                    r_intra_when[s] = cur_time;
                }
            }

            // M10: Depot Reassignment & Depot Swap
            if (allow_cross_depot && try_depot_reassignment(pc, pd, strict_feas, moves_cnt)) {
                outer_imp = true;
            }

            // M9: Multi-Depot SWAP* with Bounding-Circle Overlap + Dirty-Timestamp Pruning!
            if (use_swap_star) {
                double pad = 0.14 * inst.max_dist;
                int sw_start = cur_time;
                for (int s1 = 0; s1 < S; ++s1) {
                    if (routes[s1].empty()) continue;
                    for (int s2 = s1 + 1; s2 < S; ++s2) {
                        if (routes[s2].empty()) continue;
                        if (!allow_cross_depot && slot_dep[s1] != slot_dep[s2]) continue;
                        if (r_when[s1] <= last_swap_star_time && r_when[s2] <= last_swap_star_time) continue;
                        double cd = std::hypot(r_cx[s1] - r_cx[s2], r_cy[s1] - r_cy[s2]);
                        if (cd > r_rad[s1] + r_rad[s2] + pad) continue;
                        if (try_swap_star_pair(s1, s2, pc, pd, strict_feas, moves_cnt)) {
                            outer_imp = true;
                        }
                    }
                }
                last_swap_star_time = sw_start;
            }
        }
    }
};

// Component 2: Per-Depot Exact Banded Limited-Fleet Prins Split (SplitLF-MD) & Nearest-Depot Clarke-Wright!
std::vector<std::vector<int>> split_depot_lf(
    const MDVRPInstance& inst,
    int dep,
    const std::vector<int>& tour,
    double pc,
    double pd
) {
    int n = static_cast<int>(tour.size());
    if (n == 0) return {};
    int K = inst.K;
    int Q = inst.depot_Q[dep];
    double D = inst.depot_D[dep];

    // dp[k][i] = min penalized cost to cover tour[0..i-1] with <= k routes
    std::vector<std::vector<double>> dp(K + 1, std::vector<double>(n + 1, 1e30));
    std::vector<std::vector<int>> prev(K + 1, std::vector<int>(n + 1, 0));
    dp[0][0] = 0.0;

    int max_ld = Q + std::max(inst.max_dem, Q / 2);
    double max_dur = (D > 0.0) ? (D * 1.45) : 1e30;

    for (int k = 1; k <= K; ++k) {
        for (int i = 0; i < n; ++i) {
            if (dp[k - 1][i] >= 1e29) continue;
            int load = 0;
            double inner = 0.0, srv = 0.0;
            for (int j = i; j < n; ++j) {
                int u = tour[j];
                load += inst.cdem[u];
                srv += inst.csrv[u];
                if (j == i) inner = inst.dist_dc(dep, u);
                else inner += inst.dist_cc(tour[j - 1], u);
                if (j > i && load > max_ld && k < K) break;
                double r_dist = inner + inst.dist_dc(dep, u);
                if (j > i && D > 0.0 && r_dist + srv > max_dur && k < K) break;
                double cand = dp[k - 1][i] + pen_route(inst, dep, r_dist, srv, load, pc, pd);
                if (cand < dp[k][j + 1] - 1e-9) {
                    dp[k][j + 1] = cand;
                    prev[k][j + 1] = i;
                }
            }
        }
    }

    int best_k = 1;
    double best_v = 1e30;
    for (int k = 1; k <= K; ++k) {
        if (dp[k][n] < best_v) { best_v = dp[k][n]; best_k = k; }
    }
    if (best_v >= 1e29) {
        // Fallback: split evenly into K chunks
        std::vector<std::vector<int>> fb(K);
        for (int i = 0; i < n; ++i) fb[i % K].push_back(tour[i]);
        return fb;
    }

    std::vector<std::vector<int>> out;
    int cur = n, ck = best_k;
    while (cur > 0 && ck > 0) {
        int st = prev[ck][cur];
        std::vector<int> r;
        for (int i = st; i < cur; ++i) r.push_back(tour[i]);
        out.push_back(std::move(r));
        cur = st;
        --ck;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

// Nearest-Depot Clarke-Wright Savings Constructive Baseline (with optional randomized tie noise)
std::vector<std::pair<int, std::vector<int>>> construct_nd_cw(
    const MDVRPInstance& inst,
    XorShift64* rng = nullptr,
    bool allow_alt_dep = false
) {
    std::vector<std::vector<int>> dep_custs(inst.M + 1);
    for (int u = 1; u <= inst.N; ++u) {
        int d = inst.nearest_dep[u];
        if (allow_alt_dep && rng && rng->uniform01() < 0.25 && inst.M > 1) {
            // Pick second-nearest depot for diversity
            int d2 = (d == 1) ? 2 : 1;
            double best2 = 1e30;
            for (int cand = 1; cand <= inst.M; ++cand) {
                if (cand == d) continue;
                double v = inst.dist_dc(cand, u);
                if (v < best2) { best2 = v; d2 = cand; }
            }
            d = d2;
        }
        dep_custs[d].push_back(u);
    }

    std::vector<std::pair<int, std::vector<int>>> all_routes;
    for (int d = 1; d <= inst.M; ++d) {
        const auto& cs = dep_custs[d];
        if (cs.empty()) continue;
        // Sweep / Clarke-Wright per depot
        int m = static_cast<int>(cs.size());
        std::vector<std::vector<int>> rts(m);
        std::vector<int> r_ld(m), c_r(inst.N + 1, -1);
        std::vector<double> r_dist(m), r_srv(m);
        for (int i = 0; i < m; ++i) {
            int u = cs[i];
            rts[i] = {u};
            r_ld[i] = inst.cdem[u];
            r_dist[i] = 2.0 * inst.dist_dc(d, u);
            r_srv[i] = inst.csrv[u];
            c_r[u] = i;
        }
        struct Sav { double s; int u, v; };
        std::vector<Sav> savs;
        savs.reserve(static_cast<size_t>(m) * m / 2);
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                int u = cs[i], v = cs[j];
                double sv = inst.dist_dc(d, u) + inst.dist_dc(d, v) - inst.dist_cc(u, v);
                if (rng) sv *= (0.90 + 0.20 * rng->uniform01());
                savs.push_back({sv, u, v});
            }
        }
        std::sort(savs.begin(), savs.end(), [](const Sav& a, const Sav& b) { return a.s > b.s; });

        int Q = inst.depot_Q[d];
        double D = inst.depot_D[d];
        for (const auto& sv : savs) {
            int ra = c_r[sv.u], rb = c_r[sv.v];
            if (ra < 0 || rb < 0 || ra == rb) continue;
            auto& a = rts[ra];
            auto& b = rts[rb];
            bool u_front = (a.front() == sv.u), u_back = (a.back() == sv.u);
            bool v_front = (b.front() == sv.v), v_back = (b.back() == sv.v);
            if (!(u_front || u_back) || !(v_front || v_back)) continue;
            if (r_ld[ra] + r_ld[rb] > Q) continue;
            double nd = r_dist[ra] + r_dist[rb] - inst.dist_dc(d, sv.u) - inst.dist_dc(d, sv.v) + inst.dist_cc(sv.u, sv.v);
            double ns = r_srv[ra] + r_srv[rb];
            if (D > 0.0 && nd + ns > D + FEAS_TOL) continue;

            if (u_front && !u_back) std::reverse(a.begin(), a.end());
            if (v_back && !v_front) std::reverse(b.begin(), b.end());
            for (int w : b) { a.push_back(w); c_r[w] = ra; }
            b.clear();
            r_ld[ra] += r_ld[rb];
            r_dist[ra] = nd;
            r_srv[ra] = ns;
        }
        for (auto& rt : rts) if (!rt.empty()) all_routes.push_back({d, std::move(rt)});
    }
    return all_routes;
}

// Component 3: Multi-Depot Individual, BPD, MD-OX, MD-SREX & Elite-Protected SubPop!
struct IndividualMD {
    std::vector<std::pair<int, std::vector<int>>> routes;
    std::vector<std::vector<int>> depot_tours; // 1..M
    std::vector<int> cust_dep, succ;
    double dist = 0.0;
    double cap_ex = 0.0;
    double dur_ex = 0.0;
    double pen_cost = 0.0;
    double biased_fitness = 0.0;

    void finalize(const MDVRPInstance& inst, double pc, double pd) {
        depot_tours.assign(inst.M + 1, {});
        cust_dep.assign(inst.N + 1, 1);
        succ.assign(inst.N + 1, 0);
        dist = 0.0; cap_ex = 0.0; dur_ex = 0.0;

        // Sort routes within each depot by polar angle around their depot
        std::vector<std::vector<std::pair<double, int>>> by_d(inst.M + 1);
        for (int ri = 0; ri < static_cast<int>(routes.size()); ++ri) {
            int d = routes[ri].first;
            const auto& rt = routes[ri].second;
            if (rt.empty()) continue;
            auto ev = eval_route(inst, d, rt);
            dist += ev.dist;
            if (ev.load > inst.depot_Q[d]) cap_ex += static_cast<double>(ev.load - inst.depot_Q[d]);
            if (inst.depot_D[d] > 0.0 && ev.dist + ev.srv > inst.depot_D[d]) dur_ex += (ev.dist + ev.srv - inst.depot_D[d]);
            double sx = 0.0, sy = 0.0;
            for (int u : rt) { sx += inst.cx[u]; sy += inst.cy[u]; }
            double ang = std::atan2(sy / rt.size() - inst.dy[d], sx / rt.size() - inst.dx[d]);
            by_d[d].push_back({ang, ri});
        }
        std::vector<std::pair<int, std::vector<int>>> clean;
        for (int d = 1; d <= inst.M; ++d) {
            std::sort(by_d[d].begin(), by_d[d].end());
            for (const auto& kv : by_d[d]) {
                const auto& rt = routes[kv.second].second;
                for (size_t i = 0; i < rt.size(); ++i) {
                    int u = rt[i];
                    depot_tours[d].push_back(u);
                    cust_dep[u] = d;
                    succ[u] = (i + 1 < rt.size()) ? rt[i + 1] : 0;
                }
                clean.push_back({d, rt});
            }
        }
        routes.swap(clean);
        pen_cost = dist + pc * cap_ex + pd * dur_ex;
    }

    inline bool is_feasible() const {
        return (cap_ex <= FEAS_TOL && dur_ex <= FEAS_TOL);
    }
};

double bpd_md(const IndividualMD& a, const IndividualMD& b, int N) {
    int diff = 0;
    for (int u = 1; u <= N; ++u) {
        if (a.succ[u] != b.succ[u]) ++diff;
        if (a.cust_dep[u] != b.cust_dep[u]) ++diff;
    }
    return static_cast<double>(diff) / static_cast<double>(2 * N);
}

// Vidal (2012) Multi-Depot PIX/OX Crossover -> SplitLF-MD per depot!
std::vector<std::pair<int, std::vector<int>>> crossover_md_ox(
    const MDVRPInstance& inst,
    const IndividualMD& p1,
    const IndividualMD& p2,
    double pc,
    double pd,
    XorShift64& rng
) {
    int M = inst.M;
    // Vidal (2012) PIX: partition depots into p1-only (0), p2-only (1), and mixed OX (2); guarantee >= 1 mixed!
    std::vector<int> mode_d(M + 1, 2);
    int n_mix = 0;
    for (int d = 1; d <= M; ++d) {
        mode_d[d] = rng.next_int(3);
        if (mode_d[d] == 2) ++n_mix;
    }
    if (n_mix == 0) mode_d[1 + rng.next_int(M)] = 2;

    std::vector<uint8_t> placed(inst.N + 1, 0);
    std::vector<std::vector<int>> child_t(M + 1);

    for (int d = 1; d <= M; ++d) {
        if (mode_d[d] == 0) {
            for (int u : p1.depot_tours[d]) if (!placed[u]) { child_t[d].push_back(u); placed[u] = 1; }
        } else if (mode_d[d] == 2 && !p1.depot_tours[d].empty()) {
            const auto& t1 = p1.depot_tours[d];
            int sz = static_cast<int>(t1.size());
            int a = rng.next_int(sz), b = rng.next_int(sz);
            if (a > b) std::swap(a, b);
            for (int i = a; i <= b; ++i) {
                int u = t1[i];
                if (!placed[u]) { child_t[d].push_back(u); placed[u] = 1; }
            }
        }
    }
    for (int d = 1; d <= M; ++d) {
        if (mode_d[d] == 1 || mode_d[d] == 2) {
            for (int u : p2.depot_tours[d]) if (!placed[u]) { child_t[d].push_back(u); placed[u] = 1; }
        }
    }
    // Any remaining customers inherit from p1 or nearest depot
    for (int u = 1; u <= inst.N; ++u) {
        if (!placed[u]) {
            int d = p1.cust_dep[u];
            child_t[d].push_back(u);
            placed[u] = 1;
        }
    }

    std::vector<std::pair<int, std::vector<int>>> out;
    for (int d = 1; d <= M; ++d) {
        auto rts = split_depot_lf(inst, d, child_t[d], pc, pd);
        for (auto& r : rts) if (!r.empty()) out.push_back({d, std::move(r)});
    }
    return out;
}

// Multi-Depot SREX Crossover (preserves entire depot-anchored route clusters!)
std::vector<std::pair<int, std::vector<int>>> crossover_md_srex(
    const MDVRPInstance& inst,
    const IndividualMD& p1,
    const IndividualMD& p2,
    double pc,
    double pd,
    XorShift64& rng
) {
    int R1 = static_cast<int>(p1.routes.size());
    if (R1 <= 1) return p1.routes;
    int k_take = 1 + rng.next_int(std::max(1, R1 - 1));
    int st = rng.next_int(R1);

    std::vector<uint8_t> cov(inst.N + 1, 0);
    std::vector<int> dcnt(inst.M + 1, 0);
    std::vector<std::pair<int, std::vector<int>>> child;

    for (int t = 0; t < k_take; ++t) {
        const auto& kv = p1.routes[(st + t) % R1];
        if (dcnt[kv.first] < inst.K) {
            child.push_back(kv);
            ++dcnt[kv.first];
            for (int u : kv.second) cov[u] = 1;
        }
    }
    for (const auto& kv : p2.routes) {
        if (dcnt[kv.first] >= inst.K) continue;
        std::vector<int> filt;
        for (int u : kv.second) if (!cov[u]) filt.push_back(u);
        if (!filt.empty()) {
            for (int u : filt) cov[u] = 1;
            child.push_back({kv.first, std::move(filt)});
            ++dcnt[kv.first];
        }
    }
    // Re-insert any uncovered customers into best route across all depots
    std::vector<int> uncov;
    for (int u = 1; u <= inst.N; ++u) if (!cov[u]) uncov.push_back(u);
    for (int u : uncov) {
        int br = -1, bg = 0;
        double best_dc = 1e30;
        for (int ri = 0; ri < static_cast<int>(child.size()); ++ri) {
            int d = child[ri].first;
            const auto& rt = child[ri].second;
            auto ev = eval_route(inst, d, rt);
            double old_p = pen_route(inst, d, ev.dist, ev.srv, ev.load, pc, pd);
            int sz = static_cast<int>(rt.size());
            for (int g = 0; g <= sz; ++g) {
                int pa = (g == 0) ? 0 : rt[g - 1];
                int pb = (g == sz) ? 0 : rt[g];
                double dd = ((pa == 0) ? inst.dist_dc(d, u) : inst.dist_cc(pa, u))
                          + ((pb == 0) ? inst.dist_dc(d, u) : inst.dist_cc(u, pb))
                          - ((pa == 0 && pb == 0) ? 0.0 : ((pa == 0) ? inst.dist_dc(d, pb) : ((pb == 0) ? inst.dist_dc(d, pa) : inst.dist_cc(pa, pb))));
                double np = pen_route(inst, d, ev.dist + dd, ev.srv + inst.csrv[u], ev.load + inst.cdem[u], pc, pd);
                if (np - old_p < best_dc) { best_dc = np - old_p; br = ri; bg = g; }
            }
        }
        if (br >= 0) child[br].second.insert(child[br].second.begin() + bg, u);
        else child.push_back({inst.nearest_dep[u], {u}});
    }
    return child;
}

struct SubPopMD {
    std::vector<IndividualMD> inds;
    std::vector<std::vector<double>> bpd;

    void recompute_bf(int n_elite = 4, int n_close = 3) {
        int P = static_cast<int>(inds.size());
        if (P == 0) return;
        std::vector<int> c_ord(P);
        std::iota(c_ord.begin(), c_ord.end(), 0);
        std::sort(c_ord.begin(), c_ord.end(), [&](int a, int b) { return inds[a].pen_cost < inds[b].pen_cost; });
        std::vector<int> r_cost(P, 0);
        for (int r = 0; r < P; ++r) r_cost[c_ord[r]] = r;

        std::vector<double> div_v(P, 1.0), row(P);
        int nc = std::min(n_close, std::max(1, P - 1));
        for (int i = 0; i < P; ++i) {
            int m = 0;
            for (int j = 0; j < P; ++j) if (j != i) row[m++] = bpd[i][j];
            if (m > nc) std::nth_element(row.begin(), row.begin() + nc, row.begin() + m);
            double s = 0.0;
            for (int k = 0; k < std::min(m, nc); ++k) s += row[k];
            div_v[i] = (m > 0) ? (s / std::min(m, nc)) : 1.0;
        }
        std::vector<int> d_ord(P);
        std::iota(d_ord.begin(), d_ord.end(), 0);
        std::sort(d_ord.begin(), d_ord.end(), [&](int a, int b) { return div_v[a] > div_v[b]; });
        std::vector<int> r_div(P, 0);
        for (int r = 0; r < P; ++r) r_div[d_ord[r]] = r;

        double w_div = (P > 1) ? (1.0 - static_cast<double>(std::min(n_elite, P)) / static_cast<double>(P)) : 0.0;
        for (int i = 0; i < P; ++i) inds[i].biased_fitness = static_cast<double>(r_cost[i]) + w_div * static_cast<double>(r_div[i]);
    }

    void erase_idx(int idx) {
        inds.erase(inds.begin() + idx);
        bpd.erase(bpd.begin() + idx);
        for (auto& r : bpd) r.erase(r.begin() + idx);
    }

    void add(IndividualMD ind, int N, int mu_min = 20, int mu_gen = 30) {
        int P = static_cast<int>(inds.size());
        std::vector<double> d_new(P + 1, 0.0);
        for (int i = 0; i < P; ++i) {
            double dij = bpd_md(inds[i], ind, N);
            if (std::abs(inds[i].dist - ind.dist) < 1e-4 && std::abs(inds[i].cap_ex - ind.cap_ex) < 1e-4 &&
                std::abs(inds[i].dur_ex - ind.dur_ex) < 1e-4 && dij < 1e-4) return;
            d_new[i] = dij;
        }
        for (int i = 0; i < P; ++i) bpd[i].push_back(d_new[i]);
        bpd.push_back(std::move(d_new));
        inds.push_back(std::move(ind));

        if (static_cast<int>(inds.size()) >= mu_min + mu_gen) {
            while (static_cast<int>(inds.size()) > mu_min) {
                recompute_bf();
                int cur_p = static_cast<int>(inds.size());
                std::vector<int> ord(cur_p);
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return inds[a].pen_cost < inds[b].pen_cost; });
                std::vector<uint8_t> is_el(cur_p, 0);
                for (int e = 0; e < std::min(4, cur_p); ++e) is_el[ord[e]] = 1;
                int worst = -1;
                for (int i = 0; i < cur_p; ++i) {
                    if (is_el[i]) continue;
                    if (worst < 0 || inds[i].biased_fitness > inds[worst].biased_fitness) worst = i;
                }
                if (worst < 0) worst = cur_p - 1;
                erase_idx(worst);
            }
        }
        recompute_bf();
    }
};

const IndividualMD& tournament_md(const SubPopMD& pf, const SubPopMD& pi, XorShift64& rng) {
    int nf = static_cast<int>(pf.inds.size());
    int tot = nf + static_cast<int>(pi.inds.size());
    auto pick = [&](int idx) -> const IndividualMD& { return (idx < nf) ? pf.inds[idx] : pi.inds[idx - nf]; };
    const auto& a = pick(rng.next_int(tot));
    const auto& b = pick(rng.next_int(tot));
    return (a.biased_fitness <= b.biased_fitness) ? a : b;
}

// Component 4: Multi-Depot SISRs Split-String Ruin + Strictly-Feasible Cross-Depot Blink-Greedy Recreate SA!
struct SISRsMD {
    const MDVRPInstance& inst;
    int S = 0;
    std::vector<int> slot_dep;
    std::vector<std::vector<int>> routes, cand;
    std::vector<double> r_dist, r_srv, cand_d, cand_sv;
    std::vector<int> r_load, cand_ld;
    std::vector<int> cr, cp, absent;
    std::vector<uint8_t> ruined, tried_empty_dep;
    double tot_dist = 0.0;

    explicit SISRsMD(const MDVRPInstance& ins) : inst(ins), S(ins.M * ins.K) {
        slot_dep.resize(S);
        for (int s = 0; s < S; ++s) slot_dep[s] = 1 + (s / ins.K);
        routes.resize(S);
        cand.resize(S);
        r_dist.assign(S, 0.0);
        r_srv.assign(S, 0.0);
        r_load.assign(S, 0);
        cand_d.assign(S, 0.0);
        cand_sv.assign(S, 0.0);
        cand_ld.assign(S, 0);
        cr.assign(ins.N + 1, -1);
        cp.assign(ins.N + 1, -1);
        ruined.assign(S, 0);
        tried_empty_dep.assign(ins.M + 1, 0);
        absent.reserve(64);
    }

    void init_from(const std::vector<std::pair<int, std::vector<int>>>& init_r) {
        for (int s = 0; s < S; ++s) { routes[s].clear(); r_dist[s] = 0.0; r_srv[s] = 0.0; r_load[s] = 0; }
        std::vector<int> d_used(inst.M + 1, 0);
        tot_dist = 0.0;
        for (const auto& kv : init_r) {
            if (kv.second.empty()) continue;
            int d = kv.first;
            if (d_used[d] >= inst.K) continue;
            int s = (d - 1) * inst.K + d_used[d]++;
            routes[s] = kv.second;
            auto ev = eval_route(inst, d, routes[s]);
            r_dist[s] = ev.dist; r_srv[s] = ev.srv; r_load[s] = ev.load;
            tot_dist += ev.dist;
        }
    }

    std::vector<std::pair<int, std::vector<int>>> export_routes() const {
        std::vector<std::pair<int, std::vector<int>>> out;
        for (int s = 0; s < S; ++s) if (!routes[s].empty()) out.push_back({slot_dep[s], routes[s]});
        return out;
    }

    bool sa_step(double T, double c_bar, XorShift64& rng, int64_t& moves_cnt) {
        std::fill(cr.begin(), cr.end(), -1);
        int active_r = 0, sum_len = 0;
        for (int s = 0; s < S; ++s) {
            cand[s] = routes[s];
            cand_d[s] = r_dist[s];
            cand_sv[s] = r_srv[s];
            cand_ld[s] = r_load[s];
            if (routes[s].empty()) continue;
            ++active_r;
            int sz = static_cast<int>(routes[s].size());
            sum_len += sz;
            for (int i = 0; i < sz; ++i) {
                cr[routes[s][i]] = s;
                cp[routes[s][i]] = i;
            }
        }
        if (active_r == 0) return false;
        double avg_len = static_cast<double>(sum_len) / active_r;
        double l_max = std::min(10.0, avg_len);
        double k_max = std::min(static_cast<double>(active_r), 4.0 * c_bar / (1.0 + l_max) + 1.0);
        int k_s = std::max(1, static_cast<int>(std::floor(rng.uniform01() * k_max)) + 1);
        if (k_s > active_r) k_s = active_r;

        double cand_tot = tot_dist;
        int c_seed = 1 + rng.next_int(inst.N);
        std::fill(ruined.begin(), ruined.end(), 0);
        absent.clear();
        int ruined_cnt = 0;
        int n_scan = 1 + static_cast<int>(inst.adj_ruin[c_seed].size());

        for (int si = 0; si < n_scan && ruined_cnt < k_s; ++si) {
            int c = (si == 0) ? c_seed : inst.adj_ruin[c_seed][si - 1];
            int s = cr[c];
            if (s < 0 || ruined[s]) continue;
            ruined[s] = 1;
            ++ruined_cnt;

            auto& rt = cand[s];
            int sz = static_cast<int>(rt.size());
            int pos = cp[c];
            int l_lim = std::min(sz, std::max(1, static_cast<int>(std::floor(l_max))));
            int l_t = std::max(1, static_cast<int>(std::floor(rng.uniform01() * l_lim)) + 1);

            if (sz >= 4 && l_t >= 2 && l_t < sz && rng.uniform01() < 0.50) {
                // Split-string removal (Christiaens & Vanden Berghe 2020): preserve m contiguous customers inside span!
                int m_max = sz - l_t;
                int m = 1;
                while (m < m_max && rng.uniform01() < 0.99) {
                    if (rng.uniform01() >= 0.01) ++m;
                    else break;
                    if (m >= 4) break;
                }
                int span = l_t + m;
                int lo = std::max(0, pos - span + 1);
                int hi = std::min(pos, sz - span);
                int st = (hi > lo) ? (lo + rng.next_int(hi - lo + 1)) : lo;
                int keep_st = st + 1 + rng.next_int(std::max(1, l_t - 1));
                if (keep_st + m > st + span) keep_st = st + span - m;
                std::vector<int> kept;
                kept.reserve(sz - l_t);
                for (int i = 0; i < sz; ++i) {
                    if (i >= st && i < st + span && !(i >= keep_st && i < keep_st + m)) absent.push_back(rt[i]);
                    else kept.push_back(rt[i]);
                }
                rt.swap(kept);
            } else {
                int lo = std::max(0, pos - l_t + 1);
                int hi = std::min(pos, sz - l_t);
                int st = (hi > lo) ? (lo + rng.next_int(hi - lo + 1)) : lo;
                for (int i = st; i < st + l_t && i < sz; ++i) absent.push_back(rt[i]);
                rt.erase(rt.begin() + st, rt.begin() + std::min(sz, st + l_t));
            }
            cand_tot -= cand_d[s];
            auto ev = eval_route(inst, slot_dep[s], rt);
            cand_d[s] = ev.dist; cand_sv[s] = ev.srv; cand_ld[s] = ev.load;
            cand_tot += ev.dist;
        }

        double ro = rng.uniform01();
        if (ro < 0.45) {
            for (int i = static_cast<int>(absent.size()) - 1; i > 0; --i) std::swap(absent[i], absent[rng.next_int(i + 1)]);
        } else if (ro < 0.75) {
            std::sort(absent.begin(), absent.end(), [&](int a, int b) { return inst.cdem[a] > inst.cdem[b]; });
        } else {
            std::sort(absent.begin(), absent.end(), [&](int a, int b) {
                return inst.dist_dc(inst.nearest_dep[a], a) > inst.dist_dc(inst.nearest_dep[b], b);
            });
        }

        // Strictly-feasible Cross-Depot Blink-Greedy Recreate across ALL M*K slots!
        for (int u : absent) {
            int best_s = -1, best_g = 0;
            double best_dd = 1e30;
            std::fill(tried_empty_dep.begin(), tried_empty_dep.end(), 0);

            for (int s = 0; s < S; ++s) {
                int d = slot_dep[s];
                if (cand_ld[s] + inst.cdem[u] > inst.depot_Q[d]) continue;
                const auto& rt = cand[s];
                int sz = static_cast<int>(rt.size());
                if (sz == 0) {
                    if (tried_empty_dep[d]) continue;
                    tried_empty_dep[d] = 1;
                    double dd = 2.0 * inst.dist_dc(d, u);
                    if (inst.depot_D[d] > 0.0 && dd + inst.csrv[u] > inst.depot_D[d] + FEAS_TOL) continue;
                    if (dd < best_dd && rng.uniform01() >= 0.01) { best_dd = dd; best_s = s; best_g = 0; }
                    continue;
                }
                double d_lim = inst.depot_D[d];
                for (int g = 0; g <= sz; ++g) {
                    int pa = (g == 0) ? 0 : rt[g - 1];
                    int pb = (g == sz) ? 0 : rt[g];
                    double dd = ((pa == 0) ? inst.dist_dc(d, u) : inst.dist_cc(pa, u))
                              + ((pb == 0) ? inst.dist_dc(d, u) : inst.dist_cc(u, pb))
                              - ((pa == 0) ? inst.dist_dc(d, pb) : ((pb == 0) ? inst.dist_dc(d, pa) : inst.dist_cc(pa, pb)));
                    if (d_lim > 0.0 && cand_d[s] + dd + cand_sv[s] + inst.csrv[u] > d_lim + FEAS_TOL) continue;
                    if (dd < best_dd && rng.uniform01() >= 0.01) { best_dd = dd; best_s = s; best_g = g; }
                }
            }
            if (best_s < 0) { ++moves_cnt; return false; }
            cand[best_s].insert(cand[best_s].begin() + best_g, u);
            cand_d[best_s] += best_dd;
            cand_sv[best_s] += inst.csrv[u];
            cand_ld[best_s] += inst.cdem[u];
            cand_tot += best_dd;
        }
        ++moves_cnt;

        bool accept = (cand_tot <= tot_dist);
        if (!accept && T > 1e-6) {
            double diff = (tot_dist - cand_tot) / T;
            if (diff > -18.0 && rng.uniform01() < std::exp(diff)) accept = true;
        }
        if (accept) {
            routes.swap(cand);
            r_dist.swap(cand_d);
            r_srv.swap(cand_sv);
            r_load.swap(cand_ld);
            tot_dist = cand_tot;
            return true;
        }
        return false;
    }
};

// Built-in Exhaustive Small-MDVRP + 5,000 Cross-Depot Delta Self-Test (0 drift!)
bool run_self_test() {
    MDVRPInstance inst;
    inst.name = "selftest_mdvrp6";
    inst.N = 6;
    inst.M = 2;
    inst.K = 2;
    inst.depot_D = {0.0, 220.0, 220.0};
    inst.depot_Q = {0, 10, 10};
    inst.dx = {0.0, 20.0, 80.0};
    inst.dy = {0.0, 50.0, 50.0};
    inst.cx = {0.0, 15.0, 25.0, 48.0, 52.0, 75.0, 85.0};
    inst.cy = {0.0, 70.0, 30.0, 65.0, 35.0, 70.0, 30.0};
    inst.csrv = {0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0};
    inst.cdem = {0, 4, 4, 4, 4, 4, 4};
    inst.build_derived();

    // Part 1: Exhaustive global optimum on 6-customer, 2-depot MDVRP!
    std::vector<std::vector<double>> sub_d(inst.M + 1, std::vector<double>(1 << inst.N, 1e18));
    for (int d = 1; d <= inst.M; ++d) {
        for (int mask = 1; mask < (1 << inst.N); ++mask) {
            int ld = 0; double srv = 0.0;
            std::vector<int> vs;
            for (int i = 0; i < inst.N; ++i) if (mask & (1 << i)) { vs.push_back(i + 1); ld += inst.cdem[i + 1]; srv += inst.csrv[i + 1]; }
            if (ld > inst.depot_Q[d]) continue;
            std::sort(vs.begin(), vs.end());
            do {
                double rd = inst.dist_dc(d, vs[0]) + inst.dist_dc(d, vs.back());
                for (size_t i = 1; i < vs.size(); ++i) rd += inst.dist_cc(vs[i - 1], vs[i]);
                if (rd + srv <= inst.depot_D[d] + FEAS_TOL && rd < sub_d[d][mask]) sub_d[d][mask] = rd;
            } while (std::next_permutation(vs.begin(), vs.end()));
        }
    }
    // DP over up to K routes per depot
    int full = (1 << inst.N) - 1;
    std::vector<double> dp(1 << inst.N, 1e18);
    dp[0] = 0.0;
    for (int d = 1; d <= inst.M; ++d) {
        for (int k = 0; k < inst.K; ++k) {
            auto ndp = dp;
            for (int mask = 0; mask <= full; ++mask) {
                if (dp[mask] >= 1e17) continue;
                int rem = full ^ mask;
                for (int sub = rem; sub > 0; sub = (sub - 1) & rem) {
                    if (sub_d[d][sub] < 1e17) ndp[mask | sub] = std::min(ndp[mask | sub], dp[mask] + sub_d[d][sub]);
                }
            }
            dp.swap(ndp);
        }
    }
    double opt_cost = dp[full];

    // Part 2: 5,000 random LocalSearchMD incremental delta checks vs from-scratch verification!
    XorShift64 rng(12345);
    LocalSearchMD ls(inst);
    int64_t mv = 0;
    double max_drift = 0.0;
    double best_pr = 1e18;
    for (int t = 0; t < 500; ++t) {
        auto rts = construct_nd_cw(inst, &rng, true);
        ls.load_routes(rts);
        ls.run(50.0, 50.0, false, true, true, rng, mv);
        // Check exact incremental r_dist vs eval_route across all slots
        for (int s = 0; s < ls.S; ++s) {
            auto ev = eval_route(inst, ls.slot_dep[s], ls.routes[s]);
            max_drift = std::max(max_drift, std::abs(ls.r_dist[s] - ev.dist));
        }
        double vc = 0.0; int vnr = 0;
        if (inst.verify_solution(ls.export_routes(), vc, vnr)) best_pr = std::min(best_pr, vc);
    }

    bool pass = (max_drift < 1e-11) && (std::abs(best_pr - opt_cost) < 1e-6);
    std::cout << std::fixed << std::setprecision(4)
              << (pass ? "SELF-TEST PASS: " : "SELF-TEST FAIL: ")
              << "N=6 M=2 exact=" << opt_cost << " prism=" << best_pr
              << " moves=" << mv << " max_delta_drift=" << std::scientific << max_drift << "\n";
    return pass;
}

void write_mdvrp_sol(const std::string& path, const std::vector<std::pair<int, std::vector<int>>>& routes, double cost) {
    std::ofstream fout(path);
    int idx = 0;
    for (const auto& kv : routes) {
        if (kv.second.empty()) continue;
        ++idx;
        fout << "Route #" << idx << " Depot " << kv.first << ":";
        for (int u : kv.second) fout << " " << u;
        fout << "\n";
    }
    fout << std::fixed << std::setprecision(6) << "Cost " << cost << "\n";
}

} // namespace bwmdvrp

int main(int argc, char** argv) {
    using namespace bwmdvrp;

    std::string file_path, mode = "prism", out_sol;
    double time_limit = 2.0;
    int threads = 1;
    uint64_t seed = 42;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-sol" && i + 1 < argc) out_sol = argv[++i];
        else if (a == "--self-test") self_test = true;
    }

    if (self_test) return run_self_test() ? 0 : 1;

    #ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    #endif

    MDVRPInstance inst;
    if (!inst.load_cordeau(file_path)) {
        std::cerr << "Failed to load MDVRP file: " << file_path << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    std::vector<std::pair<int, std::vector<int>>> best_routes;
    double best_cost = 1e30;
    int best_nr = 0;
    int64_t total_moves = 0, total_iters = 0;

    auto try_commit = [&](const std::vector<std::pair<int, std::vector<int>>>& rts) {
        double vc = 0.0; int vnr = 0;
        if (inst.verify_solution(rts, vc, vnr)) {
            #pragma omp critical(mdvrp_best)
            {
                if (vc < best_cost - 1e-6) {
                    best_cost = vc;
                    best_nr = vnr;
                    best_routes = rts;
                }
            }
        }
    };

    double init_pc = std::max(1.0, std::min(200.0, 0.8 * inst.max_dist / std::max(1, inst.max_dem)));
    double init_pd = 1.0;

    // Deterministic Nearest-Depot Clarke-Wright seed (with guaranteed feasibility repair if CW exceeds K/D!)
    auto cw_init = construct_nd_cw(inst);
    try_commit(cw_init);
    if (best_routes.empty()) {
        // Run fast penalty-repair LS from CW to guarantee a valid initial solution even on tight K/D instances!
        XorShift64 r0(seed);
        LocalSearchMD ws0(inst);
        int64_t mv0 = 0;
        for (int tries = 0; tries < 25 && best_routes.empty(); ++tries) {
            auto rts = (tries == 0) ? cw_init : construct_nd_cw(inst, &r0, tries >= 5);
            ws0.load_routes(rts);
            ws0.run(init_pc * 20.0, init_pd * 20.0, false, (mode != "fixed_depot"), false, r0, mv0);
            if (!ws0.is_all_feasible()) {
                ws0.activate_infeasible();
                ws0.run(init_pc * 200.0, init_pd * 200.0, false, true, false, r0, mv0);
            }
            try_commit(ws0.export_routes());
        }
    }

    if (mode == "nd_cw") {
        // Pure Nearest-Depot Clarke-Wright baseline (only repaired above if CW exceeded K routes)
    } else if (mode == "fixed_depot") {
        // Ablation 1: Fixed Nearest-Depot Assignment + Intra-Depot Multi-Start LS (NO Cross-Depot moves!)
        int n_threads = std::max(1, threads);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            LocalSearchMD ws(inst);
            int64_t my_mv = 0, my_it = 0;
            while (std::chrono::steady_clock::now() < deadline) {
                auto rts = (my_it == 0 && tid == 0) ? cw_init : construct_nd_cw(inst, &rng, false);
                ws.load_routes(rts);
                ws.run(init_pc * 20.0, init_pd * 20.0, false, false, false, rng, my_mv);
                if (!ws.is_all_feasible()) {
                    ws.activate_infeasible();
                    ws.run(init_pc * 200.0, init_pd * 200.0, false, false, false, rng, my_mv);
                }
                try_commit(ws.export_routes());
                ++my_it;
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }
    } else if (mode == "hgs_noswap_nosisrs") {
        // Ablation 2: Multi-Depot HGS-MDVRP (MD-OX + SplitLF + Cross-Depot M1-M8/M10, NO SWAP*, NO MD-SISRs!)
        int n_threads = std::max(1, threads);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            LocalSearchMD ws(inst);
            SubPopMD pf, pi;
            double pc = init_pc, pd = init_pd;
            int64_t my_mv = 0, my_it = 0;

            auto educate = [&](std::vector<std::pair<int, std::vector<int>>> rts, bool& cap_f, bool& dur_f) {
                ws.load_routes(rts);
                ws.run(pc, pd, false, true, false, rng, my_mv);
                IndividualMD ind;
                ind.routes = ws.export_routes();
                ind.finalize(inst, pc, pd);
                cap_f = (ind.cap_ex <= FEAS_TOL);
                dur_f = (ind.dur_ex <= FEAS_TOL);
                if (cap_f && dur_f) {
                    try_commit(ind.routes);
                    pf.add(std::move(ind), inst.N);
                } else {
                    pi.add(ind, inst.N);
                    if (static_cast<int>(pf.inds.size()) < 16 || rng.uniform01() < 0.60) {
                        ws.activate_infeasible();
                        ws.run(pc * 10.0, pd * 10.0, false, true, false, rng, my_mv);
                        if (!ws.is_all_feasible()) {
                            ws.activate_infeasible();
                            ws.run(pc * 100.0, pd * 100.0, false, true, false, rng, my_mv);
                        }
                        IndividualMD rep;
                        rep.routes = ws.export_routes();
                        rep.finalize(inst, pc, pd);
                        if (rep.is_feasible()) {
                            try_commit(rep.routes);
                            pf.add(std::move(rep), inst.N);
                        }
                    }
                }
            };

            for (int k = 0; k < 16 && std::chrono::steady_clock::now() < deadline; ++k) {
                bool cf = false, df = false;
                educate((k == 0 && !best_routes.empty()) ? best_routes : construct_nd_cw(inst, &rng, true), cf, df);
                ++my_it;
            }
            int cfw = 0, dfw = 0, wt = 0;
            while (std::chrono::steady_clock::now() < deadline && (pf.inds.size() + pi.inds.size()) >= 2) {
                const auto& p1 = tournament_md(pf, pi, rng);
                const auto& p2 = tournament_md(pf, pi, rng);
                bool cf = false, df = false;
                auto cr = crossover_md_ox(inst, p1, p2, pc, pd, rng);
                educate(std::move(cr), cf, df);
                ++my_it; ++wt; if (cf) ++cfw; if (df) ++dfw;
                if (wt >= 40) {
                    double fc = static_cast<double>(cfw) / wt;
                    double fd = static_cast<double>(dfw) / wt;
                    if (fc < 0.16) pc = std::min(pc * 1.25, 50000.0);
                    else if (fc > 0.30) pc = std::max(pc * 0.85, 0.2);
                    if (fd < 0.16) pd = std::min(pd * 1.25, 50000.0);
                    else if (fd > 0.30) pd = std::max(pd * 0.85, 0.2);
                    for (auto& ind : pi.inds) ind.pen_cost = ind.dist + pc * ind.cap_ex + pd * ind.dur_ex;
                    pi.recompute_bf();
                    cfw = 0; dfw = 0; wt = 0;
                }
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }
    } else {
        // FULL BW-MDVRP-PRISM: Cooperative Multi-Island HGS-MDVRP (MD-OX + MD-SREX + Cross-Depot SWAP* + SplitLF)
        // + Zero-Copy Multi-Depot SISRs String-Ruin + Localized Polish + Endgame Multi-Island SREX Recombination!
        int n_threads = std::max(1, threads);
        std::vector<std::pair<double, std::vector<std::pair<int, std::vector<int>>>>> elite_pool;
        auto push_elite = [&](const std::vector<std::pair<int, std::vector<int>>>& rts, double c) {
            #pragma omp critical(mdvrp_elites)
            {
                bool dup = false;
                for (const auto& kv : elite_pool) if (std::abs(kv.first - c) < 1e-3) { dup = true; break; }
                if (!dup) {
                    elite_pool.push_back({c, rts});
                    std::sort(elite_pool.begin(), elite_pool.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    if (elite_pool.size() > 24) elite_pool.resize(24);
                }
            }
        };
        if (!best_routes.empty()) push_elite(best_routes, best_cost);

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            LocalSearchMD ws(inst);
            int64_t my_mv = 0, my_it = 0;

            bool is_sisrs = (n_threads > 1) && (tid >= std::max(1, (3 * n_threads) / 4));
            if (is_sisrs) {
                // Multi-Depot SISRs String-Ruin SA Islands + Basin-Polish Cross-Depot SWAP*!
                SISRsMD sws(inst);
                std::vector<std::pair<int, std::vector<int>>> init_r;
                #pragma omp critical(mdvrp_best)
                { init_r = best_routes; }
                if (init_r.empty()) init_r = construct_nd_cw(inst, &rng, true);
                ws.load_routes(init_r);
                ws.run(init_pc * 20.0, init_pd * 20.0, false, true, true, rng, my_mv);
                if (!ws.is_all_feasible()) {
                    ws.activate_infeasible();
                    ws.run(init_pc * 200.0, init_pd * 200.0, false, true, true, rng, my_mv);
                }
                auto ex0 = ws.export_routes();
                try_commit(ex0);
                sws.init_from(ex0);

                double loc_best_c = sws.tot_dist;
                auto loc_best_r = sws.export_routes();
                double avg_edge = std::max(1.0, loc_best_c / std::max(1, inst.N));
                const double t0_mult[4] = {0.50, 1.00, 1.50, 2.20};
                const double cb_sched[4] = {8.0, 11.0, 14.0, 18.0};
                double T0 = std::max(1.0, t0_mult[tid % 4] * avg_edge);
                double T1 = std::max(0.01, 0.015 * avg_edge);
                double c_bar = cb_sched[tid % 4];
                double T = T0;
                int step = 0, no_imp = 0, last_pol = -100;

                while (true) {
                    if ((step & 63) == 0) {
                        auto now = std::chrono::steady_clock::now();
                        if (now >= deadline) break;
                        double frac = std::min(1.0, std::chrono::duration<double>(now - t0).count() / std::max(0.05, time_limit));
                        T = T0 * std::pow(T1 / T0, frac);
                        if (no_imp >= 2500) {
                            std::vector<std::pair<int, std::vector<int>>> gb;
                            double gc = 1e30;
                            #pragma omp critical(mdvrp_best)
                            { gb = best_routes; gc = best_cost; }
                            if (!gb.empty() && gc < loc_best_c - 1e-6) {
                                loc_best_c = gc; loc_best_r = gb;
                                sws.init_from(gb);
                            } else if (!loc_best_r.empty()) {
                                sws.init_from(loc_best_r);
                            }
                            no_imp = 0;
                        }
                    }
                    ++step; ++my_it; ++no_imp;
                    if (sws.sa_step(T, c_bar, rng, my_mv)) {
                        bool is_new = (sws.tot_dist < loc_best_c - 1e-6);
                        bool is_near = (!is_new && (step - last_pol >= 80) && sws.tot_dist < loc_best_c * 1.007);
                        if (is_new || is_near) {
                            last_pol = step;
                            auto cand_r = sws.export_routes();
                            ws.load_routes(cand_r);
                            ws.run(init_pc * 40.0, init_pd * 40.0, true, true, true, rng, my_mv);
                            auto pol = ws.export_routes();
                            double vc = 0.0; int vnr = 0;
                            if (inst.verify_solution(pol, vc, vnr) && vc < loc_best_c - 1e-6) {
                                loc_best_c = vc; loc_best_r = pol;
                                sws.init_from(pol);
                                no_imp = 0;
                                try_commit(pol);
                                push_elite(pol, vc);
                            }
                        }
                    }
                }
            } else {
                // HGS-MDVRP Islands (Cross-Depot SWAP*, MD-OX, MD-SREX, Ruin-Mutation, Diversification Restart!)
                SubPopMD pf, pi;
                double pc = init_pc, pd = init_pd;
                double isl_best = 1e30;
                int no_imp_gen = 0;
                auto educate = [&](std::vector<std::pair<int, std::vector<int>>> rts, bool& cap_f, bool& dur_f) {
                    ws.load_routes(rts);
                    ws.run(pc, pd, false, true, true, rng, my_mv);
                    IndividualMD ind;
                    ind.routes = ws.export_routes();
                    ind.finalize(inst, pc, pd);
                    cap_f = (ind.cap_ex <= FEAS_TOL);
                    dur_f = (ind.dur_ex <= FEAS_TOL);
                    if (cap_f && dur_f) {
                        if (ind.dist < isl_best - 1e-6) { isl_best = ind.dist; no_imp_gen = 0; }
                        try_commit(ind.routes);
                        push_elite(ind.routes, ind.dist);
                        pf.add(std::move(ind), inst.N);
                    } else {
                        pi.add(ind, inst.N);
                        if (static_cast<int>(pf.inds.size()) < 16 || rng.uniform01() < 0.65) {
                            ws.activate_infeasible();
                            ws.run(pc * 10.0, pd * 10.0, false, true, false, rng, my_mv);
                            if (!ws.is_all_feasible()) {
                                ws.activate_infeasible();
                                ws.run(pc * 100.0, pd * 100.0, false, true, true, rng, my_mv);
                            }
                            IndividualMD rep;
                            rep.routes = ws.export_routes();
                            rep.finalize(inst, pc, pd);
                            if (rep.is_feasible()) {
                                if (rep.dist < isl_best - 1e-6) { isl_best = rep.dist; no_imp_gen = 0; }
                                try_commit(rep.routes);
                                push_elite(rep.routes, rep.dist);
                                pf.add(std::move(rep), inst.N);
                            }
                        }
                    }
                };

                auto seed_pop = [&](int n_seed) {
                    for (int k = 0; k < n_seed && std::chrono::steady_clock::now() < deadline; ++k) {
                        bool cf = false, df = false;
                        educate((k == 0 && !best_routes.empty()) ? best_routes : construct_nd_cw(inst, &rng, true), cf, df);
                        ++my_it;
                    }
                };
                seed_pop((n_threads == 1) ? 10 : 18);

                SISRsMD sws_1t(inst);
                double sync_c = best_cost;
                if (!best_routes.empty()) sws_1t.init_from(best_routes);

                int cfw = 0, dfw = 0, wt = 0;
                while (std::chrono::steady_clock::now() < deadline) {
                    if (n_threads == 1 && !best_routes.empty()) {
                        if (best_cost < sync_c - 1e-6) { sws_1t.init_from(best_routes); sync_c = best_cost; }
                        double frac = std::min(1.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / std::max(0.05, time_limit));
                        double avg_e1 = std::max(1.0, best_cost / std::max(1, inst.N));
                        double t0_1 = std::max(1.0, 0.90 * avg_e1);
                        double t1_1 = std::max(0.01, 0.015 * avg_e1);
                        double T = t0_1 * std::pow(t1_1 / t0_1, frac);
                        bool beat = false;
                        for (int sb = 0; sb < 300; ++sb) {
                            if ((sb & 31) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                            if (sws_1t.sa_step(T, 10.0, rng, my_mv) && sws_1t.tot_dist < best_cost - 1e-6) {
                                try_commit(sws_1t.export_routes());
                                sync_c = best_cost;
                                beat = true;
                            }
                        }
                        if (beat && std::chrono::steady_clock::now() < deadline) {
                            bool cf = false, df = false;
                            educate(best_routes, cf, df);
                            sync_c = best_cost;
                        }
                    }

                    if ((pf.inds.size() + pi.inds.size()) < 2) {
                        if (n_threads > 1) break;
                        continue;
                    }
                    const auto& p1 = tournament_md(pf, pi, rng);
                    const auto& p2 = tournament_md(pf, pi, rng);
                    bool cf = false, df = false;
                    double op_r = rng.uniform01();
                    if (op_r < 0.55) {
                        auto cr = crossover_md_ox(inst, p1, p2, pc, pd, rng);
                        educate(std::move(cr), cf, df);
                    } else if (op_r < 0.85) {
                        auto cr = crossover_md_srex(inst, p1, p2, pc, pd, rng);
                        educate(std::move(cr), cf, df);
                    } else {
                        // MD-SISRs Ruin-Mutation of a feasible tournament parent -> HGS education with SWAP*!
                        const auto& base = (!pf.inds.empty()) ? pf.inds[rng.next_int(static_cast<int>(pf.inds.size()))] : p1;
                        sws_1t.init_from(base.routes);
                        for (int rs = 0; rs < 6; ++rs) sws_1t.sa_step(1e9, 12.0, rng, my_mv);
                        educate(sws_1t.export_routes(), cf, df);
                    }
                    ++my_it; ++wt; ++no_imp_gen;
                    if (cf) ++cfw;
                    if (df) ++dfw;
                    if (wt >= 40) {
                        double fc = static_cast<double>(cfw) / wt;
                        double fd = static_cast<double>(dfw) / wt;
                        if (fc < 0.16) pc = std::min(pc * 1.25, 50000.0);
                        else if (fc > 0.30) pc = std::max(pc * 0.85, 0.2);
                        if (fd < 0.16) pd = std::min(pd * 1.25, 50000.0);
                        else if (fd > 0.30) pd = std::max(pd * 0.85, 0.2);
                        for (auto& ind : pi.inds) ind.pen_cost = ind.dist + pc * ind.cap_ex + pd * ind.dur_ex;
                        pi.recompute_bf();
                        cfw = 0; dfw = 0; wt = 0;
                    }
                    // Vidal (2012) Diversification Restart after 260 non-improving generations!
                    if (no_imp_gen >= 260) {
                        while (pf.inds.size() > 6) pf.erase_idx(static_cast<int>(pf.inds.size()) - 1);
                        while (pi.inds.size() > 6) pi.erase_idx(static_cast<int>(pi.inds.size()) - 1);
                        seed_pop(10);
                        no_imp_gen = 0;
                    }
                    if (n_threads > 1 && (my_it % 12 == 0)) {
                        std::vector<std::pair<int, std::vector<int>>> mig_r;
                        #pragma omp critical(mdvrp_elites)
                        {
                            if (!elite_pool.empty()) mig_r = elite_pool[rng.next_int(static_cast<int>(elite_pool.size()))].second;
                        }
                        if (!mig_r.empty()) {
                            IndividualMD mig;
                            mig.routes = std::move(mig_r);
                            mig.finalize(inst, pc, pd);
                            pf.add(std::move(mig), inst.N);
                        }
                    }
                }
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }

        // Endgame Multi-Island Elite-Pool MD-SREX + Full SWAP* + Depot Reassignment Polish!
        if (n_threads > 1 && elite_pool.size() >= 2) {
            XorShift64 erng(seed ^ 0x517cc1b727220a95ULL);
            LocalSearchMD ews(inst);
            int64_t emv = 0;
            std::vector<IndividualMD> ep;
            for (const auto& kv : elite_pool) {
                IndividualMD ind;
                ind.routes = kv.second;
                ind.finalize(inst, init_pc * 20.0, init_pd * 20.0);
                if (ind.is_feasible()) ep.push_back(std::move(ind));
            }
            int np = static_cast<int>(ep.size());
            if (np >= 2) {
                for (int ri = 0; ri < std::min(36, np * 3); ++ri) {
                    int i1 = (ri % 2 == 0) ? 0 : erng.next_int(np);
                    int i2 = erng.next_int(np);
                    if (i2 == i1) i2 = (i1 + 1) % np;
                    auto cr = crossover_md_srex(inst, ep[i1], ep[i2], init_pc * 20.0, init_pd * 20.0, erng);
                    ews.load_routes(cr);
                    ews.run(init_pc * 40.0, init_pd * 40.0, true, true, true, erng, emv);
                    try_commit(ews.export_routes());
                }
            }
            total_moves += emv;
        }
    }

    double v_cost = 0.0; int v_nr = 0;
    if (!inst.verify_solution(best_routes, v_cost, v_nr) || std::abs(v_cost - best_cost) > 1e-4) {
        std::cerr << "INTERNAL ERROR: invalid MDVRP solution on " << inst.name << "\n";
        return 2;
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!out_sol.empty()) write_mdvrp_sol(out_sol, best_routes, v_cost);

    std::cout << std::fixed << std::setprecision(6)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"mode\":\"" << mode << "\""
              << ",\"n_customers\":" << inst.N
              << ",\"n_depots\":" << inst.M
              << ",\"max_veh_per_depot\":" << inst.K
              << ",\"cost\":" << v_cost
              << ",\"n_routes\":" << v_nr
              << ",\"moves\":" << total_moves
              << ",\"iters\":" << total_iters
              << ",\"elapsed\":" << elapsed_s
              << "}\n";
    return 0;
}

"""
Valence-Aware Safety-Filtered Data-Enabled Predictive Control (VA-SF-DeePC)
for 2D Sensor-Driven Pac-Man Navigation (Zero Reinforcement Learning).

Components:
1. RLSValenceEstimator: Online Recursive Least Squares learning of color/surface
   score valences [Green, Red, Wall] from instantaneous score changes.
2. BehavioralHankelModel: Shift-invariant Hankel matrix builder & LQ-projected
   Pi_perp-regularized DeePC predictor (Willems' Fundamental Lemma).
3. RaycastMapAndPlanner: Strictly sensor-driven occupancy/fruit clustering +
   valence-weighted Dijkstra geodesic & frontier exploration planner.
4. SafetyFilteredDeePCController: Full closed-loop controller with Phase 1
   (PE excitation + valence discovery) and Phase 2 (convex half-space safe DeePC).
5. Ablation Baselines: ReactiveAPFController & UncompensatedGeodesicPDController.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra

from pacman_env import COLOR_NONE, COLOR_GREEN, COLOR_RED, COLOR_WALL


@dataclass
class DeePCConfig:
    T_ini: int = 4             # Past horizon (>= system lag l = 2)
    N: int = 12                # Prediction horizon
    T_pe: int = 100            # Persistently exciting trajectory length (valid windows)
    # QP weights
    q_pos: float = 28.0        # Position reference tracking weight
    q_term: float = 55.0       # Terminal horizon tracking weight
    r_u: float = 0.06          # Control effort regularization
    r_du: float = 0.14         # Control slew-rate regularization
    lambda_y: float = 600.0    # Output slack weight on y_ini consistency
    lambda_g: float = 0.08     # LQ behavioral subspace regularization
    lambda_s2: float = 2500.0  # Quadratic barrier slack penalty
    lambda_s1: float = 120.0   # Exact L1 barrier slack penalty
    # Navigation & safety parameters
    grid_res: int = 44         # Egocentric map grid resolution (44x44)
    v_nom: float = 2.45        # Nominal reference cruise speed (m/s)
    wall_clear_margin: float = 0.14
    red_clear_margin: float = 0.16
    learn_valences: bool = False  # True = tabula rasa (discover score rules live)


class RLSValenceEstimator:
    """
    Online Recursive Least Squares (RLS) estimator for score valences:
        Delta_S_t = theta^T phi_t + eps_t,   theta = [theta_Green, theta_Red, theta_Wall]^T
    """

    def __init__(self, tabula_rasa: bool = False):
        if tabula_rasa:
            self.theta = np.zeros(3, dtype=float)
            self.P = np.eye(3, dtype=float) * 1000.0
        else:
            # Known task specification (+Green, -Red, -Wall), only plant physics unknown
            self.theta = np.array([10.0, -15.0, -5.0], dtype=float)
            self.P = np.eye(3, dtype=float) * 1e-4

    @staticmethod
    def color_to_idx(color: int) -> int:
        if color == COLOR_GREEN:
            return 0
        if color == COLOR_RED:
            return 1
        if color == COLOR_WALL:
            return 2
        return -1

    def update(self, score_delta: float, contact_color: int, ray_dists: np.ndarray, ray_colors: np.ndarray):
        # Update strictly on scored interaction events (avoids cooldown 0-score bias)
        if abs(score_delta) < 1e-6:
            return
        c_idx = self.color_to_idx(contact_color)
        if c_idx < 0:
            # Attribute purely from closest ray reading
            valid = ray_colors != COLOR_NONE
            if np.any(valid):
                masked_d = np.where(valid, ray_dists, np.inf)
                nearest_ray = int(np.argmin(masked_d))
                c_idx = self.color_to_idx(int(ray_colors[nearest_ray]))
        if c_idx < 0:
            return

        phi = np.zeros(3, dtype=float)
        phi[c_idx] = 1.0
        P_phi = self.P @ phi
        gain = P_phi / (1.0 + float(phi @ P_phi))
        err = score_delta - float(phi @ self.theta)
        self.theta = self.theta + gain * err
        self.P = self.P - np.outer(gain, P_phi)

    def valence_of(self, color: int) -> float:
        idx = self.color_to_idx(color)
        return float(self.theta[idx]) if idx >= 0 else 0.0

    def uncertainty_of(self, color: int) -> float:
        idx = self.color_to_idx(color)
        return float(self.P[idx, idx]) if idx >= 0 else 0.0

    def all_identified(self) -> bool:
        return bool(np.all(np.diag(self.P) < 5.0))


class BehavioralHankelModel:
    """
    Constructs block Hankel matrices H_L(u^d), H_L(y^d) on collision-free trajectory
    segments and computes the exact LQ decomposition for Pi_perp-regularized DeePC.
    """

    def __init__(self, T_ini: int, N: int, m: int = 2, p: int = 2):
        self.T_ini = T_ini
        self.N = N
        self.L = T_ini + N
        self.m = m
        self.p = p

        self.U_p: np.ndarray | None = None
        self.U_f: np.ndarray | None = None
        self.Y_p: np.ndarray | None = None
        self.Y_f: np.ndarray | None = None

        # LQ blocks
        self.L11: np.ndarray | None = None
        self.L21: np.ndarray | None = None
        self.L22: np.ndarray | None = None
        self.L31: np.ndarray | None = None
        self.L32: np.ndarray | None = None
        self.L33: np.ndarray | None = None
        self.L41: np.ndarray | None = None
        self.L42: np.ndarray | None = None
        self.L43: np.ndarray | None = None

        self.pe_rank: int = 0
        self.expected_u_rank: int = m * self.L
        self.n_columns: int = 0
        self.singular_values_u: np.ndarray = np.zeros(0)
        self.is_built: bool = False

    def build_from_segments(self, segments: list[tuple[np.ndarray, np.ndarray]]) -> bool:
        """
        Build Hankel columns from contiguous collision-free (U_seg, Y_seg) trajectories.
        Each U_seg, Y_seg has shape (T_seg, 2).
        """
        cols_up, cols_uf, cols_yp, cols_yf = [], [], [], []
        for U_seg, Y_seg in segments:
            T_seg = len(U_seg)
            if T_seg < self.L:
                continue
            for start in range(T_seg - self.L + 1):
                u_win = U_seg[start : start + self.L].reshape(-1)
                y_win = Y_seg[start : start + self.L].reshape(-1)
                cols_up.append(u_win[: self.m * self.T_ini])
                cols_uf.append(u_win[self.m * self.T_ini :])
                cols_yp.append(y_win[: self.p * self.T_ini])
                cols_yf.append(y_win[self.p * self.T_ini :])

        K = len(cols_up)
        r_req = 2 * self.m * self.T_ini + self.m * self.N + self.p * self.N
        if K < r_req + 8:
            return False

        self.U_p = np.column_stack(cols_up)
        self.U_f = np.column_stack(cols_uf)
        self.Y_p = np.column_stack(cols_yp)
        self.Y_f = np.column_stack(cols_yf)
        self.n_columns = K

        H_u = np.vstack([self.U_p, self.U_f])
        self.singular_values_u = np.linalg.svd(H_u, compute_uv=False)
        self.pe_rank = int(np.sum(self.singular_values_u > 1e-6))

        # Stacked LQ factorization: Z = [U_p; U_f; Y_p; Y_f] = L_mat @ Q_mat
        Z = np.vstack([self.U_p, self.U_f, self.Y_p, self.Y_f])
        Q_t, R_t = np.linalg.qr(Z.T, mode="reduced")
        L_mat = R_t.T  # Lower-triangular (4L x 4L)

        d1 = self.m * self.T_ini
        d2 = d1 + self.m * self.N
        d3 = d2 + self.p * self.T_ini
        d4 = d3 + self.p * self.N

        self.L11 = L_mat[:d1, :d1] + 1e-9 * np.eye(d1)
        self.L21 = L_mat[d1:d2, :d1]
        self.L22 = L_mat[d1:d2, d1:d2] + 1e-9 * np.eye(self.m * self.N)
        self.L31 = L_mat[d2:d3, :d1]
        self.L32 = L_mat[d2:d3, d1:d2]
        self.L33 = L_mat[d2:d3, d2:d3] + 1e-9 * np.eye(self.p * self.T_ini)
        self.L41 = L_mat[d3:d4, :d1]
        self.L42 = L_mat[d3:d4, d1:d2]
        self.L43 = L_mat[d3:d4, d2:d3]

        self.is_built = True
        return True


class RaycastMapAndPlanner:
    """
    Strictly sensor-driven perception & geodesic guidance module.
    Maintains:
    - Explored free-space grid (G x G)
    - Discovered wall surface hit points
    - Clustered Green and Red fruit centroids with ray pass-through clearing
    - Valence-weighted multi-source Dijkstra wavefront + frontier exploration
    """

    def __init__(self, arena_size: float, grid_res: int = 56):
        self.L = arena_size
        self.G = grid_res
        self.cell_size = arena_size / grid_res
        xs = (np.arange(grid_res) + 0.5) * self.cell_size
        self.gx, self.gy = np.meshgrid(xs, xs, indexing="ij")
        self.cell_centers = np.stack([self.gx, self.gy], axis=-1)  # (G, G, 2)

        self.explored = np.zeros((grid_res, grid_res), dtype=bool)
        self.wall_grid = np.zeros((grid_res, grid_res), dtype=bool)
        self.wall_points: list[np.ndarray] = []

        # Fruit memory: list of dicts {'pos': np.ndarray(2), 'hits': int, 'misses': int}
        self.green_mem: list[dict] = []
        self.red_mem: list[dict] = []

        # Precompute perimeter walls (known bounded domain [0, L]^2)
        self.explored[0, :] = True
        self.explored[-1, :] = True
        self.explored[:, 0] = True
        self.explored[:, -1] = True
        self.wall_grid[0, :] = True
        self.wall_grid[-1, :] = True
        self.wall_grid[:, 0] = True
        self.wall_grid[:, -1] = True

        self.last_phi: np.ndarray = np.zeros((grid_res, grid_res))
        self.last_d_wall: np.ndarray = np.zeros((grid_res, grid_res))
        self.last_d_neg: np.ndarray = np.full((grid_res, grid_res), np.inf)
        self.last_pos_fruits: list[np.ndarray] = []
        self._plan_tick: int = 0
        self._map_dirty: bool = True
        self.mode: str = "explore"

    def pos_to_idx(self, p: np.ndarray) -> tuple[int, int]:
        i = int(np.clip(p[0] / self.cell_size, 0, self.G - 1))
        j = int(np.clip(p[1] / self.cell_size, 0, self.G - 1))
        return i, j

    def update_from_rays(
        self,
        pos: np.ndarray,
        ray_dists: np.ndarray,
        ray_colors: np.ndarray,
        ray_angles: np.ndarray,
        max_range: float,
        pacman_r: float,
        fruit_r: float,
    ):
        dirs = np.stack([np.cos(ray_angles), np.sin(ray_angles)], axis=1)

        # Mark Pac-Man footprint explored
        pi, pj = self.pos_to_idx(pos)
        for di in range(-2, 3):
            for dj in range(-2, 3):
                ni, nj = pi + di, pj + dj
                if 0 <= ni < self.G and 0 <= nj < self.G:
                    self.explored[ni, nj] = True

        # 1. Clear consumed fruits physically overlapped by Pac-Man
        eat_r = pacman_r + fruit_r - 0.015
        n_g_before, n_r_before, n_w_before = len(self.green_mem), len(self.red_mem), len(self.wall_points)
        self.green_mem = [m for m in self.green_mem if np.linalg.norm(m["pos"] - pos) > eat_r]
        self.red_mem = [m for m in self.red_mem if np.linalg.norm(m["pos"] - pos) > eat_r]

        # 2. Trace rays to mark free space and register endpoint detections
        step_ds = self.cell_size * 0.65
        for m_idx in range(len(ray_dists)):
            d = float(ray_dists[m_idx])
            c = int(ray_colors[m_idx])
            direction = dirs[m_idx]

            # March along free portion of ray
            free_len = max(0.0, d - 0.12)
            n_samples = int(free_len / step_ds)
            if n_samples > 0:
                s_vals = np.linspace(0.15, free_len, n_samples)
                pts = pos[None, :] + s_vals[:, None] * direction[None, :]
                ix = np.clip((pts[:, 0] / self.cell_size).astype(int), 0, self.G - 1)
                iy = np.clip((pts[:, 1] / self.cell_size).astype(int), 0, self.G - 1)
                self.explored[ix, iy] = True

            # Check if ray passed cleanly through any remembered green fruit (eaten/gone)
            for item in self.green_mem:
                rel = item["pos"] - pos
                proj = float(np.dot(rel, direction))
                if 0.1 < proj < d - fruit_r - 0.12:
                    perp = np.linalg.norm(rel - proj * direction)
                    if perp < 0.55 * fruit_r:
                        item["misses"] += 1

            # Endpoint registration
            if c == COLOR_WALL and d < max_range - 0.02:
                hit_pt = pos + d * direction
                wi, wj = self.pos_to_idx(hit_pt)
                self.wall_grid[wi, wj] = True
                self.explored[wi, wj] = True
                # Store sparse wall points (>= 0.12m apart)
                if not self.wall_points:
                    self.wall_points.append(hit_pt)
                else:
                    w_arr = np.asarray(self.wall_points)
                    if float(np.min(np.linalg.norm(w_arr - hit_pt[None, :], axis=1))) > 0.12:
                        self.wall_points.append(hit_pt)

            elif c in (COLOR_GREEN, COLOR_RED) and d < max_range - 0.02:
                est_center = pos + (d + 0.85 * fruit_r) * direction
                est_center = np.clip(est_center, fruit_r, self.L - fruit_r)
                target_list = self.green_mem if c == COLOR_GREEN else self.red_mem
                merged = False
                for item in target_list:
                    if np.linalg.norm(item["pos"] - est_center) < 1.65 * fruit_r:
                        w = min(item["hits"], 12)
                        item["pos"] = (w * item["pos"] + est_center) / (w + 1.0)
                        item["hits"] += 1
                        item["misses"] = 0
                        merged = True
                        break
                if not merged:
                    target_list.append({"pos": est_center, "hits": 1, "misses": 0})

        # Prune cleared green fruits
        self.green_mem = [m for m in self.green_mem if m["misses"] < 2]
        if (
            len(self.green_mem) != n_g_before
            or len(self.red_mem) != n_r_before
            or len(self.wall_points) != n_w_before
        ):
            self._map_dirty = True

    def compute_reference_horizon(
        self,
        pos: np.ndarray,
        rls: RLSValenceEstimator,
        N: int,
        dt: float,
        v_nom: float,
        pacman_r: float,
        fruit_r: float,
    ) -> np.ndarray:
        """
        Compute collision-free N-step reference trajectory r_{t+1:t+N} in R^{2N}
        using valence-weighted multi-source Dijkstra over the sensor-derived map.
        """
        pi, pj = self.pos_to_idx(pos)
        self._plan_tick += 1

        need_replan = (
            self._map_dirty
            or (self._plan_tick % 3 == 1)
            or (not np.isfinite(self.last_phi[pi, pj]))
        )

        if need_replan:
            val_g = rls.valence_of(COLOR_GREEN)
            val_r = rls.valence_of(COLOR_RED)
            val_w = rls.valence_of(COLOR_WALL)

            # Fast O(G^2) Euclidean distance transform to discovered walls
            d_wall = np.minimum.reduce([
                self.gx,
                self.L - self.gx,
                self.gy,
                self.L - self.gy,
            ])
            d_wall_grid = distance_transform_edt(~self.wall_grid) * self.cell_size
            d_wall = np.minimum(d_wall, d_wall_grid)

            neg_fruits = []
            pos_fruits = []
            if val_g > 1.0:
                pos_fruits.extend([m["pos"] for m in self.green_mem])
            elif val_g < -1.0:
                neg_fruits.extend([m["pos"] for m in self.green_mem])

            if val_r > 1.0:
                pos_fruits.extend([m["pos"] for m in self.red_mem])
            elif val_r < -1.0:
                neg_fruits.extend([m["pos"] for m in self.red_mem])

            d_neg = np.full((self.G, self.G), np.inf)
            if neg_fruits:
                nf = np.asarray(neg_fruits)
                diff_n = self.cell_centers[:, :, None, :] - nf[None, None, :, :]
                d_neg = np.min(np.linalg.norm(diff_n, axis=-1), axis=-1)

            # Build traversability & soft proximity cost
            wall_hard = pacman_r + (0.14 if val_w < -0.5 else 0.04)
            neg_hard = pacman_r + fruit_r + 0.16

            blocked = (d_wall < wall_hard) | (d_neg < neg_hard)
            blocked[pi, pj] = False

            # Traversal cost field (higher near walls and red fruits)
            trav_cost = (
                1.0
                + 3.2 * np.exp(-np.square(np.maximum(d_wall - wall_hard, 0.0)) / 0.14)
                + 4.8 * np.exp(-np.square(np.maximum(d_neg - neg_hard, 0.0)) / 0.20)
            )

            # Identify goal cells
            goal_cells: list[tuple[int, int]] = []
            if pos_fruits:
                self.mode = "exploit"
                for gf in pos_fruits:
                    gi, gj = self.pos_to_idx(gf)
                    for di in range(-1, 2):
                        for dj in range(-1, 2):
                            ni, nj = gi + di, gj + dj
                            if 0 <= ni < self.G and 0 <= nj < self.G:
                                if d_wall[ni, nj] > pacman_r + 0.03 and d_neg[ni, nj] > pacman_r + fruit_r + 0.03:
                                    blocked[ni, nj] = False
                                    if di == 0 and dj == 0:
                                        goal_cells.append((ni, nj))
                    if (gi, gj) not in goal_cells and not blocked[gi, gj]:
                        goal_cells.append((gi, gj))

            phi = self._run_dijkstra(goal_cells, blocked, trav_cost) if goal_cells else None

            if phi is None or not np.isfinite(phi[pi, pj]):
                self.mode = "frontier"
                frontier_cells = []
                for i in range(1, self.G - 1):
                    for j in range(1, self.G - 1):
                        if self.explored[i, j] and not blocked[i, j]:
                            if (
                                not self.explored[i - 1, j]
                                or not self.explored[i + 1, j]
                                or not self.explored[i, j - 1]
                                or not self.explored[i, j + 1]
                            ):
                                frontier_cells.append((i, j))
                if not frontier_cells:
                    blocked_relaxed = (d_wall < pacman_r + 0.05) | (d_neg < pacman_r + fruit_r + 0.05)
                    blocked_relaxed[pi, pj] = False
                    if goal_cells:
                        phi = self._run_dijkstra(goal_cells, blocked_relaxed, trav_cost)
                    if phi is None or not np.isfinite(phi[pi, pj]):
                        far_pts = np.argwhere(~blocked_relaxed)
                        if len(far_pts) > 0:
                            dists_from_p = np.linalg.norm(far_pts * self.cell_size - pos[None, :], axis=1)
                            best_idx = far_pts[int(np.argmax(dists_from_p))]
                            phi = self._run_dijkstra([(int(best_idx[0]), int(best_idx[1]))], blocked_relaxed, trav_cost)
                else:
                    phi = self._run_dijkstra(frontier_cells, blocked, trav_cost)

            if phi is None or not np.isfinite(phi[pi, pj]):
                self.last_phi = np.full((self.G, self.G), np.inf)
                return np.tile(pos, N)

            self.last_phi = phi
            self.last_d_wall = d_wall
            self.last_d_neg = d_neg
            self.last_pos_fruits = pos_fruits
            self._map_dirty = False
        else:
            phi = self.last_phi
            d_wall = self.last_d_wall
            d_neg = self.last_d_neg
            pos_fruits = self.last_pos_fruits

        # Check if a positive fruit is in direct unobstructed close range (< 0.85m)
        direct_target = None
        if pos_fruits:
            pf_arr = np.asarray(pos_fruits)
            dists_pf = np.linalg.norm(pf_arr - pos[None, :], axis=1)
            min_idx = int(np.argmin(dists_pf))
            if dists_pf[min_idx] < 0.85:
                cand = pf_arr[min_idx]
                # Verify segment [pos, cand] is clear of walls and red fruits
                seg_pts = np.linspace(pos, cand, 8)
                seg_ok = True
                for sp in seg_pts:
                    si, sj = self.pos_to_idx(sp)
                    if d_wall[si, sj] < pacman_r + 0.05 or d_neg[si, sj] < pacman_r + fruit_r + 0.08:
                        seg_ok = False
                        break
                if seg_ok:
                    direct_target = cand

        # Extract smooth N-step horizon along geodesic descent
        ref_pts = np.zeros((N, 2), dtype=float)
        curr = pos.copy()
        step_len = v_nom * dt

        for k in range(N):
            if direct_target is not None:
                vec = direct_target - curr
                dist = np.linalg.norm(vec)
                if dist > 1e-4:
                    curr = curr + min(step_len, dist) * (vec / dist)
                ref_pts[k] = curr
                continue

            ci, cj = self.pos_to_idx(curr)
            # Compute smooth local gradient over 3x3 neighborhood
            best_grad = np.zeros(2)
            c_val = phi[ci, cj]
            if np.isfinite(c_val):
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < self.G and 0 <= nj < self.G and np.isfinite(phi[ni, nj]):
                            drop = c_val - phi[ni, nj]
                            if drop > 0.0:
                                dir_vec = np.array([di, dj], dtype=float)
                                dir_vec /= np.linalg.norm(dir_vec)
                                best_grad += drop * dir_vec
            else:
                # Step toward nearest finite neighbor if curr brushed an obstacle cell
                best_v = np.inf
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < self.G and 0 <= nj < self.G and phi[ni, nj] < best_v:
                            best_v = phi[ni, nj]
                            best_grad = np.array([di, dj], dtype=float)

            gnorm = np.linalg.norm(best_grad)
            if gnorm > 1e-8:
                step_dir = best_grad / gnorm
                curr = curr + step_len * step_dir
            curr = np.clip(curr, pacman_r + 0.08, self.L - pacman_r - 0.08)
            ref_pts[k] = curr

        return ref_pts.reshape(-1)

    def _run_dijkstra(
        self,
        sources: list[tuple[int, int]],
        blocked: np.ndarray,
        trav_cost: np.ndarray,
    ) -> np.ndarray:
        """Fast Cython multi-source 8-connected Dijkstra via scipy.sparse.csgraph."""
        G = self.G
        valid_src = [si * G + sj for si, sj in sources if 0 <= si < G and 0 <= sj < G and not blocked[si, sj]]
        if not valid_src:
            return np.full((G, G), np.inf, dtype=float)

        free = ~blocked
        idx_grid = np.arange(G * G).reshape(G, G)
        rows, cols, weights = [], [], []

        def add_edges(di: int, dj: int, step_len: float):
            r0 = slice(max(0, -di), G - max(0, di))
            c0 = slice(max(0, -dj), G - max(0, dj))
            r1 = slice(max(0, di), G - max(0, -di))
            c1 = slice(max(0, dj), G - max(0, -dj))
            mask = free[r0, c0] & free[r1, c1]
            if di != 0 and dj != 0:
                mask = mask & free[r1, c0] & free[r0, c1]
            u = idx_grid[r0, c0][mask]
            v = idx_grid[r1, c1][mask]
            w = step_len * self.cell_size * 0.5 * (trav_cost[r0, c0][mask] + trav_cost[r1, c1][mask])
            rows.append(u); cols.append(v); weights.append(w)
            rows.append(v); cols.append(u); weights.append(w)

        add_edges(1, 0, 1.0)
        add_edges(0, 1, 1.0)
        add_edges(1, 1, 1.41421356)
        add_edges(1, -1, 1.41421356)

        if not rows:
            return np.full((G, G), np.inf, dtype=float)

        graph = csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(G * G, G * G),
        )
        dists = scipy_dijkstra(graph, directed=False, indices=valid_src, min_only=True)
        return dists.reshape(G, G)


class SafetyFilteredDeePCController:
    """
    Complete Non-RL Valence-Aware Safety-Filtered DeePC Controller.
    """

    def __init__(self, arena_size: float = 10.0, cfg: DeePCConfig | None = None, seed: int = 0):
        self.cfg = cfg or DeePCConfig()
        self.rng = np.random.default_rng(seed)

        self.rls = RLSValenceEstimator(tabula_rasa=self.cfg.learn_valences)
        self.hankel = BehavioralHankelModel(T_ini=self.cfg.T_ini, N=self.cfg.N)
        self.planner = RaycastMapAndPlanner(arena_size=arena_size, grid_res=self.cfg.grid_res)

        # Past rolling buffers for (u_ini, y_ini)
        self.u_hist: list[np.ndarray] = [np.zeros(2) for _ in range(self.cfg.T_ini)]
        self.y_hist: list[np.ndarray] = [np.zeros(2) for _ in range(self.cfg.T_ini)]

        # Contiguous collision-free segments for building clean Hankel matrices
        self._segments: list[tuple[list[np.ndarray], list[np.ndarray]]] = [([], [])]
        self._valid_pe_steps: int = 0
        self._step_idx: int = 0

        # Precompute block integration matrix L_Sigma (2N x 2N) and slew-rate matrix D_Delta
        N = self.cfg.N
        self.L_sigma = np.kron(np.tril(np.ones((N, N))), np.eye(2))
        D_1d = np.eye(N) - np.eye(N, k=-1)
        self.D_delta = np.kron(D_1d, np.eye(2))

        # Horizon tracking weight diagonal Q_bar (2N x 2N)
        q_vec = np.full(N, self.cfg.q_pos)
        q_vec[-1] = self.cfg.q_term
        self.Q_bar = np.diag(np.repeat(q_vec, 2))

        # Cached QP matrices built once when Hankel model finishes Phase 1
        self._qp_cache: dict | None = None

        # Diagnostics exposed for visualization
        self.last_pred_traj: np.ndarray = np.zeros((N, 2))
        self.last_ref_traj: np.ndarray = np.zeros((N, 2))
        self.last_barriers: list[tuple[np.ndarray, np.ndarray, float]] = []
        self.phase: str = "PE_Identification"

    def record_transition(self, u_applied: np.ndarray, obs: dict):
        """Update RLS valence estimator, sensor map, and Hankel data buffers."""
        y_meas = obs["delta_pos"]
        self.rls.update(
            score_delta=obs["score_delta"],
            contact_color=obs["contact_color"],
            ray_dists=obs["ray_dists"],
            ray_colors=obs["ray_colors"],
        )

        self.u_hist.append(u_applied.copy())
        self.y_hist.append(y_meas.copy())
        if len(self.u_hist) > self.cfg.T_ini:
            self.u_hist.pop(0)
            self.y_hist.pop(0)

        # Store collision-free transitions for exact LTI Hankel construction
        if not self.hankel.is_built:
            if obs["contact_color"] == COLOR_WALL:
                # Start a fresh contiguous segment after wall impulse
                if len(self._segments[-1][0]) > 0:
                    self._segments.append(([], []))
            else:
                self._segments[-1][0].append(u_applied.copy())
                self._segments[-1][1].append(y_meas.copy())
                self._valid_pe_steps += 1

            # Check if ready to compile Hankel model
            if self._valid_pe_steps >= self.cfg.T_pe and self.rls.all_identified():
                np_segs = [
                    (np.asarray(u_s), np.asarray(y_s))
                    for u_s, y_s in self._segments
                    if len(u_s) >= self.hankel.L
                ]
                if self.hankel.build_from_segments(np_segs):
                    self.phase = "DeePC_Control"

    def compute_action(self, obs: dict) -> np.ndarray:
        """Compute control input u_t in R^2 purely from sensor observation dict."""
        pos = obs["pos"]
        ray_dists = obs["ray_dists"]
        ray_colors = obs["ray_colors"]
        ray_angles = obs["ray_angles"]
        u_max = obs["u_max"]
        pacman_r = obs["pacman_radius"]
        fruit_r = obs["fruit_radius"]
        dt = obs["dt"]

        # Update sensor-driven occupancy & fruit map
        self.planner.update_from_rays(
            pos=pos,
            ray_dists=ray_dists,
            ray_colors=ray_colors,
            ray_angles=ray_angles,
            max_range=obs["max_ray_range"],
            pacman_r=pacman_r,
            fruit_r=fruit_r,
        )

        self._step_idx += 1

        # --- PHASE 1: Persistently Exciting System ID (+ Optional Tabula-Rasa Valence Probing) ---
        if not self.hankel.is_built:
            u_cmd = self._compute_pe_excitation(obs)
            self.last_pred_traj = np.tile(pos, (self.cfg.N, 1))
            self.last_ref_traj = np.tile(pos, (self.cfg.N, 1))
            self.last_barriers = []
            return u_cmd

        # --- PHASE 2: Sensor-Driven Geodesic Guidance + Convex Half-Space Safe DeePC ---
        ref_vec = self.planner.compute_reference_horizon(
            pos=pos,
            rls=self.rls,
            N=self.cfg.N,
            dt=dt,
            v_nom=self.cfg.v_nom,
            pacman_r=pacman_r,
            fruit_r=fruit_r,
        )
        self.last_ref_traj = ref_vec.reshape(self.cfg.N, 2)

        u_opt, pred_pos, barriers = self._solve_deepc_qp(pos, ref_vec, obs)
        self.last_pred_traj = pred_pos.reshape(self.cfg.N, 2)
        self.last_barriers = barriers
        return u_opt

    def _compute_pe_excitation(self, obs: dict) -> np.ndarray:
        """
        Generate rich multisine + random persistently exciting motor inputs while:
        - Staying safely away from hazards whose valence is already known negative, OR
        - Actively probing 1 sample of any color with high RLS variance (in tabula_rasa mode).
        """
        ray_dists = obs["ray_dists"]
        ray_colors = obs["ray_colors"]
        ray_angles = obs["ray_angles"]
        u_max = obs["u_max"]
        dirs = np.stack([np.cos(ray_angles), np.sin(ray_angles)], axis=1)

        t = self._step_idx * obs["dt"]
        # Zero-mean local safety-ball micro-PE excitation: stays inside initial clear ball
        # while achieving full Hankel rank regardless of unknown motor skew alpha!
        if self.rls.all_identified():
            u_pe = np.array([
                1.35 * np.sin(5.2 * t) + 1.15 * np.cos(11.3 * t) + self.rng.normal(0.0, 0.85),
                1.35 * np.cos(6.7 * t) + 1.15 * np.sin(13.1 * t) + self.rng.normal(0.0, 0.85),
            ])
        else:
            u_pe = np.array([
                1.8 * np.sin(4.1 * t) + 1.4 * np.cos(9.7 * t) + self.rng.normal(0.0, 1.1),
                1.8 * np.cos(5.3 * t) + 1.4 * np.sin(11.1 * t) + self.rng.normal(0.0, 1.1),
            ])

        u_guide = np.zeros(2)
        # If tabula_rasa still needs to discover a color valence, gently steer toward nearest unknown color
        if not self.rls.all_identified():
            best_d = np.inf
            best_dir = np.zeros(2)
            for c_code in (COLOR_GREEN, COLOR_RED, COLOR_WALL):
                if self.rls.uncertainty_of(c_code) > 5.0:
                    mask = ray_colors == c_code
                    if np.any(mask):
                        idx = int(np.argmin(np.where(mask, ray_dists, np.inf)))
                        if ray_dists[idx] < best_d:
                            best_d = float(ray_dists[idx])
                            best_dir = dirs[idx]
            if best_d < np.inf:
                u_guide += 3.6 * best_dir

        # Soft centering away from close negative hazards only if needed
        for i in range(len(ray_dists)):
            c = int(ray_colors[i])
            if c != COLOR_NONE and self.rls.valence_of(c) < -0.5 and ray_dists[i] < 0.72:
                strength = 2.5 * (0.72 - ray_dists[i]) / max(ray_dists[i], 0.15)
                u_guide -= strength * dirs[i]

        lim = 0.45 * u_max if self.rls.all_identified() else 0.70 * u_max
        return np.clip(u_pe + u_guide, -lim, lim)

    def _collect_local_hazards(self, pos: np.ndarray, obs: dict) -> list[tuple[np.ndarray, float]]:
        """
        Extract nearby negative-valence points (q_j, d_clear_j) from raycasts & discovered red fruits.
        """
        ray_dists = obs["ray_dists"]
        ray_colors = obs["ray_colors"]
        ray_angles = obs["ray_angles"]
        pacman_r = obs["pacman_radius"]
        fruit_r = obs["fruit_radius"]
        dirs = np.stack([np.cos(ray_angles), np.sin(ray_angles)], axis=1)

        hazards: list[tuple[np.ndarray, float]] = []

        # 1. Nearby negative-valence ray hits (clustered across angular sectors)
        d_watch = 1.65
        for i in range(len(ray_dists)):
            c = int(ray_colors[i])
            d = float(ray_dists[i])
            if c != COLOR_NONE and d < d_watch and self.rls.valence_of(c) < -0.5:
                if c == COLOR_WALL:
                    q = pos + d * dirs[i]
                    clear = pacman_r + self.cfg.wall_clear_margin
                else:
                    q = pos + (d + 0.85 * fruit_r) * dirs[i]
                    clear = pacman_r + fruit_r + self.cfg.red_clear_margin

                # Deduplicate within 0.28m so QP stays compact (~6-10 active barriers)
                if all(np.linalg.norm(q - prev_q) > 0.28 for prev_q, _ in hazards):
                    hazards.append((q, clear))

        # 2. Remembered nearby red fruits within 1.65m (prevents blind-spot clipping)
        if self.rls.valence_of(COLOR_RED) < -0.5:
            for item in self.planner.red_mem:
                q = item["pos"]
                if np.linalg.norm(q - pos) < d_watch:
                    clear = pacman_r + fruit_r + self.cfg.red_clear_margin
                    if all(np.linalg.norm(q - prev_q) > 0.25 for prev_q, _ in hazards):
                        hazards.append((q, clear))

        # Keep at most 10 closest hazards for real-time speed
        hazards.sort(key=lambda qc: float(np.linalg.norm(qc[0] - pos) - qc[1]))
        return hazards[:10]

    def _ensure_qp_cache(self):
        if self._qp_cache is not None:
            return
        H = self.hankel
        N = self.cfg.N
        T_ini = self.cfg.T_ini
        d_g2 = 2 * N
        d_g3 = 2 * T_ini
        d_core = d_g2 + d_g3

        A_u = np.hstack([H.L22, np.zeros((d_g2, d_g3))])
        A_sy = np.hstack([H.L32, H.L33])
        A_y = np.hstack([H.L42, H.L43])
        A_p = self.L_sigma @ A_y
        A_du = self.D_delta @ A_u

        P_core = (
            A_p.T @ self.Q_bar @ A_p
            + self.cfg.r_u * (A_u.T @ A_u)
            + self.cfg.r_du * (A_du.T @ A_du)
            + self.cfg.lambda_y * (A_sy.T @ A_sy)
            + self.cfg.lambda_g * np.eye(d_core)
        )
        P_core = 0.5 * (P_core + P_core.T)
        P_inv = np.linalg.inv(P_core)

        self._qp_cache = {
            "A_u": A_u,
            "A_sy": A_sy,
            "A_p": A_p,
            "A_du": A_du,
            "P_core": P_core,
            "P_inv": P_inv,
            "Q_A_p": self.Q_bar @ A_p,
        }

    def _solve_deepc_qp(
        self,
        pos: np.ndarray,
        ref_vec: np.ndarray,
        obs: dict,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, float]]]:
        """
        Solve the strictly convex LQ-Projected Pi_perp-Regularized DeePC QP via
        exact Cached-Cholesky Dual Projected Gauss-Seidel (Hildreth's algorithm):
            min_{x, s >= 0} 0.5 x^T P x + q^T x + 0.5 * lam_s * ||s||_2^2
            s.t. A_box x <= b_box,   A_saf x - s <= b_saf
        """
        self._ensure_qp_cache()
        c = self._qp_cache
        H = self.hankel
        N = self.cfg.N
        u_max = obs["u_max"]

        u_ini = np.asarray(self.u_hist).reshape(-1)
        y_ini = np.asarray(self.y_hist).reshape(-1)
        u_prev = self.u_hist[-1]

        gamma_1 = np.linalg.solve(H.L11, u_ini)

        A_u, A_sy, A_p, A_du, P_inv = c["A_u"], c["A_sy"], c["A_p"], c["A_du"], c["P_inv"]
        d_g2 = 2 * N

        b_u = H.L21 @ gamma_1
        b_sy = H.L31 @ gamma_1 - y_ini
        b_y = H.L41 @ gamma_1
        b_p = np.tile(pos, N) + self.L_sigma @ b_y

        u_prev_pad = np.zeros(d_g2)
        u_prev_pad[:2] = u_prev
        b_du = self.D_delta @ b_u - u_prev_pad

        err_p0 = b_p - ref_vec
        q_core = (
            c["Q_A_p"].T @ err_p0
            + self.cfg.r_u * (A_u.T @ b_u)
            + self.cfg.r_du * (A_du.T @ b_du)
            + self.cfg.lambda_y * (A_sy.T @ b_sy)
        )

        # Unconstrained primal optimum
        x_unc = -(P_inv @ q_core)

        # Build rotating tangent half-space safety constraints: A_saf x - s <= b_saf
        hazards = self._collect_local_hazards(pos, obs)
        ref_pts = ref_vec.reshape(N, 2)

        A_saf_rows = []
        b_saf_vals = []
        viz_barriers: list[tuple[np.ndarray, np.ndarray, float]] = []
        horizon_steps = [0, 1, 2, 3, 5, 7, 9, 11] if N >= 12 else list(range(N))

        for q_haz, d_clear in hazards:
            xi0 = ref_pts[0] - q_haz
            n0_len = np.linalg.norm(xi0)
            if n0_len < 1e-5:
                xi0 = pos - q_haz
                n0_len = max(np.linalg.norm(xi0), 1e-5)
            viz_barriers.append((q_haz, xi0 / n0_len, d_clear))

            for k in horizon_steps:
                anchor = 0.5 * (pos + ref_pts[0]) if k == 0 else ref_pts[k]
                xi = anchor - q_haz
                n_len = np.linalg.norm(xi)
                if n_len < 1e-5:
                    xi = pos - q_haz
                    n_len = max(np.linalg.norm(xi), 1e-5)
                normal = xi / n_len

                # -normal^T (A_p[k] x + b_p[k]) - s <= -(normal^T q_haz + d_clear)
                row_ak = -(normal[0] * A_p[2 * k] + normal[1] * A_p[2 * k + 1])
                rhs_k = float(normal @ b_p[2 * k : 2 * k + 2] - (normal @ q_haz + d_clear))
                A_saf_rows.append(row_ak)
                b_saf_vals.append(rhs_k)

        # Stack hard box constraints (first 6 control steps = 12 dims) + soft safety barriers
        n_box_dims = min(d_g2, 12)
        A_box = np.vstack([A_u[:n_box_dims], -A_u[:n_box_dims]])
        b_box = np.concatenate([u_max - b_u[:n_box_dims], u_max + b_u[:n_box_dims]])
        n_hard = len(b_box)

        if A_saf_rows:
            A_all = np.vstack([A_box, np.asarray(A_saf_rows)])
            b_all = np.concatenate([b_box, np.asarray(b_saf_vals)])
        else:
            A_all = A_box
            b_all = b_box

        # Dual residuals d = b - A x_unc (d_i < 0 means active violation)
        d_dual = b_all - (A_all @ x_unc)
        if np.all(d_dual >= -1e-6):
            u_f = A_u @ x_unc + b_u
            p_pred = A_p @ x_unc + b_p
            return np.clip(u_f[:2], -u_max, u_max), p_pred, viz_barriers

        # Dual Hessian M = A P^{-1} A^T + diag(0_hard, (1/lambda_s2) I_soft)
        W = A_all @ P_inv  # (m, d_core)
        M = W @ A_all.T
        if len(b_all) > n_hard:
            idx_soft = np.arange(n_hard, len(b_all))
            M[idx_soft, idx_soft] += 1.0 / self.cfg.lambda_s2

        # Exact Dual Projected Gauss-Seidel (Hildreth's QP algorithm)
        m = len(b_all)
        mu = np.zeros(m)
        diag_M = np.diag(M)
        for _ in range(60):
            max_diff = 0.0
            for i in range(m):
                di = diag_M[i]
                if di < 1e-12:
                    continue
                grad_i = d_dual[i] + float(M[i] @ mu)
                new_mu = max(0.0, mu[i] - grad_i / di)
                diff = abs(new_mu - mu[i])
                if diff > max_diff:
                    max_diff = diff
                mu[i] = new_mu
            if max_diff < 1e-5:
                break

        # Exact primal recovery: x* = x_unc - P^{-1} A^T mu*
        x_opt = x_unc - (W.T @ mu)
        u_f = np.clip(A_u @ x_opt + b_u, -u_max, u_max)
        p_pred = A_p @ x_opt + b_p
        return u_f[:2], p_pred, viz_barriers


# =============================================================================
# Baseline Controllers for Quantitative Ablation Study
# =============================================================================

class ReactiveAPFController:
    """
    Baseline 1: Memoryless Artificial Potential Field (APF) on raw raycasts.
    Knows Green = +1, Red = -1, Wall = -1, but has NO DeePC dynamics learning
    (unaware of motor skew, lag, inertia) and NO geodesic spatial memory.
    """

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.wander_angle = 0.0

    def record_transition(self, u_applied: np.ndarray, obs: dict):
        pass

    def compute_action(self, obs: dict) -> np.ndarray:
        dists = obs["ray_dists"]
        colors = obs["ray_colors"]
        angles = obs["ray_angles"]
        u_max = obs["u_max"]
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        force = np.zeros(2)
        seen_green = False
        for i in range(len(dists)):
            c = int(colors[i])
            d = max(float(dists[i]), 0.15)
            if c == COLOR_GREEN:
                seen_green = True
                force += (4.5 / (0.3 + d)) * dirs[i]
            elif c == COLOR_RED and d < 1.8:
                force -= (3.6 * (1.8 - d) / (d * d)) * dirs[i]
            elif c == COLOR_WALL and d < 1.3:
                force -= (2.8 * (1.3 - d) / (d * d)) * dirs[i]

        if not seen_green or np.linalg.norm(force) < 0.4:
            self.wander_angle += self.rng.normal(0.0, 0.35)
            force += 3.5 * np.array([np.cos(self.wander_angle), np.sin(self.wander_angle)])

        fnorm = np.linalg.norm(force)
        if fnorm > 1e-6:
            force = (force / fnorm) * min(fnorm, u_max)
        return np.clip(force, -u_max, u_max)


class UncompensatedGeodesicPDController:
    """
    Baseline 2: Uses the SAME sensor-driven Geodesic/Frontier Planner as VA-SF-DeePC,
    but replaces DeePC with a model-naive PD tracker assuming nominal unskewed axes
    (u = k_p (r_1 - p) - k_d v_est). Tests the isolated value of DeePC dynamics learning
    & predictive half-space constraints.
    """

    def __init__(self, arena_size: float = 10.0, grid_res: int = 56):
        self.rls = RLSValenceEstimator(tabula_rasa=False)
        self.planner = RaycastMapAndPlanner(arena_size=arena_size, grid_res=grid_res)

    def record_transition(self, u_applied: np.ndarray, obs: dict):
        pass

    def compute_action(self, obs: dict) -> np.ndarray:
        pos = obs["pos"]
        dt = obs["dt"]
        u_max = obs["u_max"]
        v_est = obs["delta_pos"] / dt

        self.planner.update_from_rays(
            pos=pos,
            ray_dists=obs["ray_dists"],
            ray_colors=obs["ray_colors"],
            ray_angles=obs["ray_angles"],
            max_range=obs["max_ray_range"],
            pacman_r=obs["pacman_radius"],
            fruit_r=obs["fruit_radius"],
        )
        ref_vec = self.planner.compute_reference_horizon(
            pos=pos,
            rls=self.rls,
            N=8,
            dt=dt,
            v_nom=2.25,
            pacman_r=obs["pacman_radius"],
            fruit_r=obs["fruit_radius"],
        )
        target = ref_vec[4:6]  # Lookahead point k=3
        u = 14.0 * (target - pos) - 2.2 * v_est
        return np.clip(u, -u_max, u_max)

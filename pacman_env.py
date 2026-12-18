"""
2D Closed Pac-Man Environment with Random Interior Walls, Green/Red Fruits,
Unknown Coupled Inertial-Actuator Dynamics, and Combined Distance + Color Raycasts.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
import numpy as np


# Discrete color channels returned by raycast sensors
COLOR_NONE = 0
COLOR_GREEN = 1
COLOR_RED = 2
COLOR_WALL = 3

COLOR_NAMES = {
    COLOR_NONE: "None",
    COLOR_GREEN: "Green",
    COLOR_RED: "Red",
    COLOR_WALL: "Wall",
}


@dataclass
class EnvConfig:
    arena_size: float = 10.0
    dt: float = 0.05
    pacman_radius: float = 0.22
    fruit_radius: float = 0.20
    n_walls: int = 6
    n_green: int = 16
    n_red: int = 12
    # Sensor configuration
    n_rays: int = 36
    max_ray_range: float = 4.5
    ray_noise_std: float = 0.005
    odom_noise_std: float = 0.001
    # Unknown physical plant parameters (hidden from controller)
    mass: float = 1.0
    damping_x: float = 0.84
    damping_y: float = 0.80
    actuator_lag: float = 0.55      # tau_a in (0, 1]
    motor_skew_deg: float = 25.0    # unknown cross-axis rotation in degrees!
    u_max: float = 8.0
    process_noise_std: float = 0.008
    # Score rewards / penalties
    reward_green: float = 10.0
    penalty_red: float = -15.0
    penalty_wall: float = -5.0


class Pacman2DEnv:
    """
    2D closed continuous environment with:
    - Outer boundary walls + procedurally generated random interior wall segments
      verified for full topological connectivity,
    - Randomly placed green (+points) and red (-points) circular fruits,
    - 4th-order coupled inertial-actuator dynamics (velocity + motor lag + skew),
    - M-ray combined distance + color raycast sensors.
    """

    def __init__(self, config: EnvConfig | None = None, seed: int = 42):
        self.cfg = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.ray_angles = np.linspace(0.0, 2.0 * np.pi, self.cfg.n_rays, endpoint=False)
        self.ray_dirs = np.stack([np.cos(self.ray_angles), np.sin(self.ray_angles)], axis=1)

        # Unknown plant matrices (never exposed to the controller)
        alpha = np.deg2rad(self.cfg.motor_skew_deg)
        self._R_skew = np.array([
            [np.cos(alpha), -np.sin(alpha)],
            [np.sin(alpha),  np.cos(alpha)],
        ])
        self._D_vel = np.diag([self.cfg.damping_x, self.cfg.damping_y])

        self.walls: np.ndarray = np.zeros((0, 4))  # [x1, y1, x2, y2]
        self.wall_thickness: float = 0.10
        self.green_fruits: list[np.ndarray] = []
        self.red_fruits: list[np.ndarray] = []

        self.pos = np.zeros(2)
        self.prev_pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.act = np.zeros(2)

        self.score = 0.0
        self.steps = 0
        self.green_eaten = 0
        self.red_eaten = 0
        self.wall_hits = 0
        self._wall_cooldown = 0

        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        L = self.cfg.arena_size
        # Outer boundary segments
        boundary = [
            [0.0, 0.0, L, 0.0],
            [L, 0.0, L, L],
            [L, L, 0.0, L],
            [0.0, L, 0.0, 0.0],
        ]

        # Generate interior walls ensuring full workspace reachability
        for _ in range(50):
            interior = []
            for _w in range(self.cfg.n_walls):
                length = self.rng.uniform(1.5, 3.0)
                horiz = self.rng.random() < 0.5
                # Mix axis-aligned and angled walls for rich 2D geometry
                if self.rng.random() < 0.35:
                    angle = self.rng.uniform(-np.pi / 3, np.pi / 3)
                else:
                    angle = 0.0 if horiz else np.pi / 2.0
                cx = self.rng.uniform(1.6, L - 1.6)
                cy = self.rng.uniform(1.6, L - 1.6)
                dx = 0.5 * length * np.cos(angle)
                dy = 0.5 * length * np.sin(angle)
                x1, y1 = np.clip(cx - dx, 0.9, L - 0.9), np.clip(cy - dy, 0.9, L - 0.9)
                x2, y2 = np.clip(cx + dx, 0.9, L - 0.9), np.clip(cy + dy, 0.9, L - 0.9)
                if np.hypot(x2 - x1, y2 - y1) < 1.0:
                    continue
                # Ensure walls don't create ultra-narrow pinch points (< 0.95m) with existing walls
                cand = np.array([x1, y1, x2, y2])
                too_close = False
                for prev in interior:
                    if self._segments_min_dist(cand, np.array(prev)) < 0.95:
                        too_close = True
                        break
                if not too_close:
                    interior.append([x1, y1, x2, y2])
            cand_walls = np.array(boundary + interior, dtype=float)
            if self._check_connectivity(cand_walls):
                self.walls = cand_walls
                break
        else:
            self.walls = np.array(boundary, dtype=float)

        # Spawn Pac-Man in clear central/free space
        self.pos = self._sample_free_point(min_wall_dist=0.85, existing=[], min_obj_dist=0.0)
        self.prev_pos = self.pos.copy()
        self.vel = np.zeros(2)
        self.act = np.zeros(2)

        # Spawn Red fruits first (with generous spacing so corridors are never blocked)
        placed_red: list[np.ndarray] = []
        for _ in range(self.cfg.n_red):
            pt = self._sample_free_point(
                min_wall_dist=0.82,
                existing=[self.pos] + placed_red,
                min_obj_dist=1.05,
            )
            placed_red.append(pt)
        self.red_fruits = placed_red

        # Spawn Green fruits (reachable everywhere, safe clearance from walls and red fruits)
        placed_green: list[np.ndarray] = []
        for _ in range(self.cfg.n_green):
            pt = self._sample_free_point(
                min_wall_dist=0.58,
                existing=[self.pos] + self.red_fruits + placed_green,
                min_obj_dist=0.72,
            )
            placed_green.append(pt)
        self.green_fruits = placed_green

        self.score = 0.0
        self.steps = 0
        self.green_eaten = 0
        self.red_eaten = 0
        self.wall_hits = 0
        self._wall_cooldown = 0

        return self.observe(score_delta=0.0, last_contact_color=COLOR_NONE)

    def _sample_free_point(
        self,
        min_wall_dist: float,
        existing: list[np.ndarray],
        min_obj_dist: float,
    ) -> np.ndarray:
        L = self.cfg.arena_size
        for attempt in range(2000):
            relax = 0.85 if attempt > 1000 else 1.0
            p = self.rng.uniform(0.65, L - 0.65, size=2)
            if self._min_dist_to_walls(p) < min_wall_dist * relax:
                continue
            ok = True
            for idx, q in enumerate(existing):
                req = 1.15 if idx == 0 else min_obj_dist * relax
                if np.linalg.norm(p - q) < req:
                    ok = False
                    break
            if ok:
                return p
        return np.array([L * 0.5, L * 0.5])

    def _check_connectivity(self, walls: np.ndarray) -> bool:
        """Verify on a coarse navigation grid that all free cells form 1 connected component."""
        L = self.cfg.arena_size
        N = 40
        xs = np.linspace(0.25, L - 0.25, N)
        free = np.zeros((N, N), dtype=bool)
        clearance = self.cfg.pacman_radius + 0.14
        for i, x in enumerate(xs):
            for j, y in enumerate(xs):
                p = np.array([x, y])
                d = self._min_dist_to_walls(p, walls=walls)
                free[i, j] = d > clearance

        total_free = int(np.sum(free))
        if total_free < int(0.55 * N * N):
            return False

        start_idx = np.argwhere(free)[0]
        visited = np.zeros_like(free)
        q = deque([(int(start_idx[0]), int(start_idx[1]))])
        visited[start_idx[0], start_idx[1]] = True
        count = 0
        while q:
            ci, cj = q.popleft()
            count += 1
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < N and 0 <= nj < N and free[ni, nj] and not visited[ni, nj]:
                    visited[ni, nj] = True
                    q.append((ni, nj))
        return count == total_free

    @staticmethod
    def _point_to_segment_dist_and_proj(p: np.ndarray, segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized distance and closest point from point p to N line segments [x1,y1,x2,y2]."""
        a = segs[:, :2]
        b = segs[:, 2:]
        ab = b - a
        ap = p[None, :] - a
        denom = np.sum(ab * ab, axis=1)
        t = np.where(denom > 1e-12, np.sum(ap * ab, axis=1) / denom, 0.0)
        t = np.clip(t, 0.0, 1.0)
        closest = a + t[:, None] * ab
        diff = p[None, :] - closest
        dists = np.linalg.norm(diff, axis=1)
        return dists, closest

    def _min_dist_to_walls(self, p: np.ndarray, walls: np.ndarray | None = None) -> float:
        w = self.walls if walls is None else walls
        dists, _ = self._point_to_segment_dist_and_proj(p, w)
        # Subtract half wall thickness for interior segments (index >= 4)
        half_thick = np.zeros(len(w))
        if len(w) > 4:
            half_thick[4:] = 0.5 * self.wall_thickness
        return float(np.min(dists - half_thick))

    @classmethod
    def _segments_min_dist(cls, s1: np.ndarray, s2: np.ndarray) -> float:
        pts1 = np.linspace(s1[:2], s1[2:], 9)
        s2_arr = s2[None, :]
        dmin = np.inf
        for p in pts1:
            d, _ = cls._point_to_segment_dist_and_proj(p, s2_arr)
            dmin = min(dmin, float(d[0]))
        return dmin

    def step(self, u: np.ndarray) -> tuple[dict, float, bool, dict]:
        """Advance true Pac-Man dynamics by one control step."""
        u_cmd = np.clip(np.asarray(u, dtype=float), -self.cfg.u_max, self.cfg.u_max)
        self.prev_pos = self.pos.copy()

        # 1. Unknown coupled actuator + inertial dynamics
        self.act = (1.0 - self.cfg.actuator_lag) * self.act + self.cfg.actuator_lag * (self._R_skew @ u_cmd)
        w_proc = self.rng.normal(0.0, self.cfg.process_noise_std, size=2)
        self.vel = self._D_vel @ self.vel + (self.cfg.dt / self.cfg.mass) * self.act + w_proc
        cand_pos = self.pos + self.cfg.dt * self.vel

        score_delta = 0.0
        contact_color = COLOR_NONE
        hit_wall_this_step = False

        # 2. Wall collision detection & resolution
        dists, closest = self._point_to_segment_dist_and_proj(cand_pos, self.walls)
        half_thick = np.zeros(len(self.walls))
        if len(self.walls) > 4:
            half_thick[4:] = 0.5 * self.wall_thickness
        req_clear = self.cfg.pacman_radius + half_thick

        penetrations = req_clear - dists
        if np.any(penetrations > 0.0):
            idx = int(np.argmax(penetrations))
            normal = cand_pos - closest[idx]
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                normal = self.pos - closest[idx]
                norm_len = max(np.linalg.norm(normal), 1e-8)
            normal = normal / norm_len
            cand_pos = closest[idx] + normal * (req_clear[idx] + 0.005)
            vn = float(np.dot(self.vel, normal))
            if vn < 0.0:
                self.vel = self.vel - 1.35 * vn * normal
            hit_wall_this_step = True
            contact_color = COLOR_WALL
            if self._wall_cooldown == 0:
                score_delta += self.cfg.penalty_wall
                self.wall_hits += 1
                self._wall_cooldown = 5

        if self._wall_cooldown > 0 and not hit_wall_this_step:
            self._wall_cooldown -= 1

        # Clamp strictly inside outer arena
        L = self.cfg.arena_size
        r = self.cfg.pacman_radius
        cand_pos = np.clip(cand_pos, r + 0.002, L - r - 0.002)
        self.pos = cand_pos

        # 3. Fruit consumption check (Green & Red)
        eat_dist = self.cfg.pacman_radius + self.cfg.fruit_radius
        remaining_green = []
        for gf in self.green_fruits:
            if np.linalg.norm(self.pos - gf) <= eat_dist:
                score_delta += self.cfg.reward_green
                self.green_eaten += 1
                contact_color = COLOR_GREEN
            else:
                remaining_green.append(gf)
        self.green_fruits = remaining_green

        remaining_red = []
        for rf in self.red_fruits:
            if np.linalg.norm(self.pos - rf) <= eat_dist:
                score_delta += self.cfg.penalty_red
                self.red_eaten += 1
                contact_color = COLOR_RED
            else:
                remaining_red.append(rf)
        self.red_fruits = remaining_red

        self.score += score_delta
        self.steps += 1
        done = len(self.green_fruits) == 0

        obs = self.observe(score_delta=score_delta, last_contact_color=contact_color)
        info = {
            "green_remaining": len(self.green_fruits),
            "green_eaten": self.green_eaten,
            "red_eaten": self.red_eaten,
            "wall_hits": self.wall_hits,
            "score": self.score,
        }
        return obs, score_delta, done, info

    def cast_rays(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Cast M combined distance + color rays from Pac-Man center self.pos.
        Returns:
            ray_dists: (M,) distances in (0, max_ray_range]
            ray_colors: (M,) integer color codes in {0:None, 1:Green, 2:Red, 3:Wall}
        """
        M = self.cfg.n_rays
        Rmax = self.cfg.max_ray_range
        ray_dists = np.full(M, Rmax, dtype=float)
        ray_colors = np.full(M, COLOR_NONE, dtype=int)

        o = self.pos
        dirs = self.ray_dirs  # (M, 2)

        # --- Ray-segment intersection for walls ---
        # Ray: o + t * d (t >= 0); Segment: a + s * v (0 <= s <= 1)
        # Solve: t * d - s * v = a - o  => 2x2 cross products
        a = self.walls[:, :2]          # (W, 2)
        v = self.walls[:, 2:] - a      # (W, 2)
        ao = a - o[None, :]            # (W, 2)

        # cross(d, v) = dx * vy - dy * vx  -> shape (M, W)
        denom = dirs[:, 0:1] * v[None, :, 1] - dirs[:, 1:2] * v[None, :, 0]
        # t = cross(a - o, v) / cross(d, v)
        ao_cross_v = ao[:, 0] * v[:, 1] - ao[:, 1] * v[:, 0]  # (W,)
        # s = cross(a - o, d) / cross(d, v)
        ao_cross_d = ao[None, :, 0] * dirs[:, 1:2] - ao[None, :, 1] * dirs[:, 0:1]  # (M, W)

        valid_denom = np.abs(denom) > 1e-10
        safe_denom = np.where(valid_denom, denom, 1.0)
        t_wall = np.where(valid_denom, ao_cross_v[None, :] / safe_denom, np.inf)
        s_wall = np.where(valid_denom, ao_cross_d / safe_denom, -1.0)

        # Account for interior wall half-thickness
        half_thick = np.zeros(len(self.walls))
        if len(self.walls) > 4:
            half_thick[4:] = 0.5 * self.wall_thickness

        hit_mask = (t_wall > 1e-6) & (s_wall >= 0.0) & (s_wall <= 1.0)
        t_wall = np.where(hit_mask, np.maximum(t_wall - half_thick[None, :], 0.01), np.inf)

        min_wall_idx = np.argmin(t_wall, axis=1)
        min_wall_t = t_wall[np.arange(M), min_wall_idx]
        closer_wall = min_wall_t < ray_dists
        ray_dists = np.where(closer_wall, min_wall_t, ray_dists)
        ray_colors = np.where(closer_wall, COLOR_WALL, ray_colors)

        # --- Ray-circle intersection for fruits ---
        def intersect_circles(centers_list: list[np.ndarray], color_code: int, radius: float):
            nonlocal ray_dists, ray_colors
            if not centers_list:
                return
            C = np.asarray(centers_list)      # (F, 2)
            oc = C[None, :, :] - o[None, None, :]  # (1, F, 2)
            proj = np.sum(dirs[:, None, :] * oc, axis=2)  # (M, F)
            oc_sq = np.sum(oc * oc, axis=2)               # (1, F)
            perp_sq = oc_sq - proj * proj
            r_sq = radius * radius
            hit = (proj > 0.0) & (perp_sq <= r_sq)
            half_chord = np.sqrt(np.maximum(r_sq - perp_sq, 0.0))
            t_circ = np.where(hit, np.maximum(proj - half_chord, 0.01), np.inf)
            min_t = np.min(t_circ, axis=1)
            closer = min_t < ray_dists
            ray_dists = np.where(closer, min_t, ray_dists)
            ray_colors = np.where(closer, color_code, ray_colors)

        intersect_circles(self.green_fruits, COLOR_GREEN, self.cfg.fruit_radius)
        intersect_circles(self.red_fruits, COLOR_RED, self.cfg.fruit_radius)

        # Add realistic range sensor noise on active hits
        if self.cfg.ray_noise_std > 0.0:
            hit_any = ray_colors != COLOR_NONE
            noise = self.rng.normal(0.0, self.cfg.ray_noise_std, size=M)
            ray_dists = np.where(
                hit_any,
                np.clip(ray_dists + noise, 0.01, Rmax),
                Rmax,
            )

        return ray_dists, ray_colors

    def observe(self, score_delta: float = 0.0, last_contact_color: int = COLOR_NONE) -> dict:
        ray_dists, ray_colors = self.cast_rays()
        delta_pos = (self.pos - self.prev_pos) + self.rng.normal(0.0, self.cfg.odom_noise_std, size=2)
        return {
            "pos": self.pos.copy(),
            "delta_pos": delta_pos,
            "ray_dists": ray_dists,
            "ray_colors": ray_colors,
            "ray_angles": self.ray_angles.copy(),
            "max_ray_range": self.cfg.max_ray_range,
            "score_delta": float(score_delta),
            "contact_color": int(last_contact_color),
            "arena_size": self.cfg.arena_size,
            "pacman_radius": self.cfg.pacman_radius,
            "fruit_radius": self.cfg.fruit_radius,
            "u_max": self.cfg.u_max,
            "dt": self.cfg.dt,
        }

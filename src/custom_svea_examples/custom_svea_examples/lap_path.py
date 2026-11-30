"""The 4-corner straight-sided lap unfolded into a 1D perimeter coordinate s.

Keeps the corner waypoints exact (4 straight sides, no rounded corners) while
giving the longitudinal MPC a continuous 1D coordinate around all 4 sides:

    path.length            total perimeter across all sides [m]
    path.xy(s)             (x, y) along the straight sides at perimeter s
    path.yaw(s)            side heading at s
    path.project(x, y)     perimeter s of the closest point on the 4 sides
    path.project_on_side(...)  continuous unwrapped s during Pure Pursuit
    path.speed_limit(s)    smoothly dips speed near the 4 sharp corners
"""

import numpy as np


class LapPath:

    def __init__(self, waypoints, v_max=1.0, v_corner=0.5,
                 corner_hold=0.8, corner_ramp=2.3, step=0.05, **_unused):
        """
        waypoints    corner coordinates [[x, y], ...], connected by straight
                     sides in order and closed back to waypoints[0]
        v_max        max cruising speed on the straights [m/s]
        v_corner     max speed through the corners (matches pure_pursuit.py) [m/s]
        corner_hold  distance from each corner vertex held at v_corner [m]
        corner_ramp  distance from each corner vertex where v_max is restored [m]
        step         sample spacing for path visualisation [m]
        """
        self.corners = np.asarray(waypoints, dtype=float).reshape(-1, 2)
        self.n_sides = len(self.corners)
        nxt = np.roll(self.corners, -1, axis=0)
        vecs = nxt - self.corners
        self.side_lengths = np.linalg.norm(vecs, axis=1)
        self.side_dirs = vecs / self.side_lengths[:, None]
        self.side_starts = np.concatenate([[0.0], np.cumsum(self.side_lengths[:-1])])
        self.length = float(np.sum(self.side_lengths))

        self.v_max = float(v_max)
        self.v_corner = float(min(v_corner, v_max))
        self.corner_hold = float(corner_hold)
        self.corner_ramp = float(max(corner_ramp, corner_hold + 1e-3))

        # sampled polyline for plotting / Foxglove
        self.s = np.arange(0.0, self.length, step)
        self.x, self.y = self.xy(self.s)

    def _wrap(self, s):
        return np.mod(s, self.length)

    def _side_and_offset(self, s_wrapped):
        idx = np.searchsorted(self.side_starts, s_wrapped, side="right") - 1
        idx = np.clip(idx, 0, self.n_sides - 1)
        offset = s_wrapped - self.side_starts[idx]
        return idx, offset

    def xy(self, s):
        scalar = np.ndim(s) == 0
        sw = self._wrap(np.atleast_1d(np.asarray(s, dtype=float)))
        idx, off = self._side_and_offset(sw)
        pts = self.corners[idx] + off[:, None] * self.side_dirs[idx]
        if scalar:
            return float(pts[0, 0]), float(pts[0, 1])
        return pts[:, 0], pts[:, 1]

    def yaw(self, s):
        scalar = np.ndim(s) == 0
        sw = self._wrap(np.atleast_1d(np.asarray(s, dtype=float)))
        idx, _ = self._side_and_offset(sw)
        dirs = self.side_dirs[idx]
        ang = np.arctan2(dirs[:, 1], dirs[:, 0])
        return float(ang[0]) if scalar else ang

    def speed_limit(self, s):
        """Cruise at v_max on straights; smoothly slow to v_corner at vertices."""
        scalar = np.ndim(s) == 0
        sw = self._wrap(np.atleast_1d(np.asarray(s, dtype=float)))
        # wrapped perimeter distance to every corner vertex
        diff = np.abs(sw[:, None] - self.side_starts[None, :])
        d_corner = np.minimum(diff, self.length - diff).min(axis=1)

        tau = np.clip((d_corner - self.corner_hold)
                      / (self.corner_ramp - self.corner_hold), 0.0, 1.0)
        vlim = self.v_corner + 0.5 * (1.0 - np.cos(np.pi * tau)) * (self.v_max - self.v_corner)
        return float(vlim[0]) if scalar else vlim

    def project(self, x, y):
        """Perimeter coordinate s in [0, length) of the closest point on the 4 sides."""
        pos = np.array([x, y], dtype=float)
        best_s, best_d2 = 0.0, float("inf")
        for m in range(self.n_sides):
            proj = float(np.clip((pos - self.corners[m]) @ self.side_dirs[m],
                                 0.0, self.side_lengths[m]))
            foot = self.corners[m] + proj * self.side_dirs[m]
            d2 = float(np.sum((pos - foot) ** 2))
            if d2 < best_d2:
                best_d2 = d2
                best_s = float(self.side_starts[m] + proj)
        return best_s

    def project_on_side(self, x, y, side_idx: int, lap_count: int = 0,
                        switch_dist: float = 0.55) -> float:
        """Continuous unwrapped s while Pure Pursuit tracks ``side_idx``.

        Outside the ``switch_dist`` corner zone, this is the exact projection
        along the straight side. Right after Pure Pursuit switches early by
        ``switch_dist`` at a corner, it interpolates smoothly across the corner
        chord so s never jumps at the switch.
        """
        pos = np.array([x, y], dtype=float)
        m = side_idx % self.n_sides
        w = min(switch_dist, 0.45 * self.side_lengths[m],
                0.45 * self.side_lengths[(m - 1) % self.n_sides])
        s_corner = lap_count * self.length + float(self.side_starts[m])
        proj = float((pos - self.corners[m]) @ self.side_dirs[m])

        if proj >= w:
            return s_corner + min(proj, float(self.side_lengths[m]))

        u_prev = self.side_dirs[(m - 1) % self.n_sides]
        u_curr = self.side_dirs[m]
        a_pt = self.corners[m] - w * u_prev
        chord = w * (u_prev + u_curr)
        denom = float(chord @ chord)
        if denom < 1e-9:
            return s_corner
        tau = float(np.clip(((pos - a_pt) @ chord) / denom, 0.0, 1.0))
        return (s_corner - w) + 2.0 * w * tau

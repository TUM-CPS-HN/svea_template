"""The lap as a smooth path you can measure along (Tutorial 2, bonus).

Turns the corner waypoints of the lap into a closed path with rounded corners
and gives you:

    path.length            total lap length [m]
    path.xy(s)             (x, y) at arc length s   (wraps around the lap)
    path.yaw(s)            heading at s
    path.project(x, y)     arc length s of the closest point on the path
    path.speed_limit(s)    max speed at s so the car doesn't slide in corners

"Arc length" s just means "how many metres along the path from the start".
On a straight leg that is the same as before; on a corner it follows the curve.
"""

import numpy as np


class LapPath:

    def __init__(self, waypoints, corner_radius=0.8, v_max=1.0,
                 a_lat_max=0.5, step=0.02):
        """
        waypoints      corners of the lap, [[x, y], ...], driven in this order
                       and closed back to the first one
        corner_radius  radius of the rounded corners [m]
        v_max          top speed on straights [m/s]
        a_lat_max      max sideways acceleration in corners [m/s^2]
                       (corner speed limit = sqrt(a_lat_max * radius))
        step           spacing of the internal sample points [m]
        """
        P = np.asarray(waypoints, dtype=float).reshape(-1, 2)
        n = len(P)
        pts = []
        for i in range(n):
            prev, here, nxt = P[i - 1], P[i], P[(i + 1) % n]
            d_in = (here - prev) / np.linalg.norm(here - prev)
            d_out = (nxt - here) / np.linalg.norm(nxt - here)
            turn = np.arccos(np.clip(d_in @ d_out, -1.0, 1.0))   # corner angle
            if turn < 1e-6:
                pts.append(here)
                continue
            # where the arc meets the two straight legs
            t = corner_radius * np.tan(turn / 2)
            t = min(t, 0.45 * np.linalg.norm(here - prev),
                    0.45 * np.linalg.norm(nxt - here))
            r = t / np.tan(turn / 2)
            side = np.sign(d_in[0] * d_out[1] - d_in[1] * d_out[0])  # +1 = left turn
            start = here - d_in * t
            center = start + side * r * np.array([-d_in[1], d_in[0]])
            a0 = np.arctan2(*(start - center)[::-1])
            for k in np.linspace(0, 1, max(3, int(r * turn / step))):
                ang = a0 + side * turn * k
                pts.append(center + r * np.array([np.cos(ang), np.sin(ang)]))
        pts.append(pts[0])  # close the loop
        pts = np.array(pts)

        # resample evenly in arc length
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s_raw = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(s_raw[-1])
        self.s = np.arange(0.0, self.length, step)
        self.x = np.interp(self.s, s_raw, pts[:, 0])
        self.y = np.interp(self.s, s_raw, pts[:, 1])

        # heading and curvature (how sharply the path bends, 1/radius)
        dx, dy = np.gradient(self.x, step), np.gradient(self.y, step)
        self._yaw = np.unwrap(np.arctan2(dy, dx))
        kappa = np.abs(np.gradient(self._yaw, step))

        # speed limit: v^2 * curvature <= a_lat_max
        with np.errstate(divide="ignore"):
            vlim = np.minimum(v_max, np.sqrt(a_lat_max / np.maximum(kappa, 1e-9)))
        # smooth it, never above the raw limit: min-filter, then average
        w = max(1, int(0.4 / step))
        padded = np.concatenate([vlim[-w:], vlim, vlim[:w]])
        mins = np.array([padded[i:i + 2 * w + 1].min() for i in range(len(vlim))])
        padded = np.concatenate([mins[-w:], mins, mins[:w]])
        self._vlim = np.convolve(padded, np.ones(2 * w + 1) / (2 * w + 1), "valid")

    # -- lookups (s may be any real number; it wraps around the lap) --------

    def _wrap(self, s):
        return np.mod(s, self.length)

    def xy(self, s):
        s = self._wrap(s)
        return np.interp(s, self.s, self.x), np.interp(s, self.s, self.y)

    def yaw(self, s):
        return np.interp(self._wrap(s), self.s, self._yaw)

    def speed_limit(self, s):
        return np.interp(self._wrap(s), self.s, self._vlim, period=self.length)

    def project(self, x, y):
        """Arc length of the path point closest to (x, y)."""
        i = int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))
        return float(self.s[i])

    def track(self, x, y, s_prev=None, back=0.5, ahead=1.5):
        """Like project(), but continues from the previous value s_prev.

        Searches only from s_prev - back to s_prev + ahead, so the result
        never jumps to another leg that happens to be close, and it keeps
        growing lap after lap (it is not wrapped). Without s_prev it falls
        back to project().
        """
        if s_prev is None:
            return self.project(x, y)
        cand = np.arange(s_prev - back, s_prev + ahead, 0.01)
        px, py = self.xy(cand)
        return float(cand[np.argmin((px - x) ** 2 + (py - y) ** 2)])

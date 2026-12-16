"""Adaptive Cruise Control (ACC) for the follower car (Tutorial 3).

This file is pure Python + NumPy: NO ROS in here. That is on purpose:
  * scripts/acc_follower.py  (the ROS node that runs in the simulator / car)
  * scripts/acc_sim.py       (a fast two-car simulation without ROS)
  * tests/test_acc.py        (unit tests)
all call the SAME code from this file, so what we test is what runs.

============================================================================
WHAT PROBLEM ARE WE SOLVING?
============================================================================
Two cars drive the same lap. The LEADER (svea_a) drives normally. The
FOLLOWER (svea_b) must not drive at a fixed speed; it must choose its speed
from the situation in front of it, every control step (20 times a second):
    - far behind the leader  -> drive at a calm "cruise" speed
    - leader close ahead     -> match its speed and keep a safe gap
    - gap shrinking quickly  -> slow down early (react to the closing SPEED)
    - leader stops           -> stop behind it, never touch it
That is an Adaptive Cruise Control (ACC).

============================================================================
THE CONTROL LAW (the "constant time-gap" policy, used in real cars too)
============================================================================
Symbols (all in metres, seconds, m/s):
    gap     free road from MY front bumper to the LEADER's rear bumper,
            measured ALONG THE LAP (so it is also right inside corners)
    v       my speed,   v_lead   the leader's speed
    d0      gap we want when both cars stand still   (standstill_gap)
    h       "time gap": seconds of driving we keep as a buffer (time_headway)

    d_des = d0 + h * v                  desired gap: the faster I go, the
                                        more room I keep (like the "2-second
                                        rule" on the motorway)
    e     = gap - d_des                 gap error: > 0 too far, < 0 too close

    v_acc = v + k_rel * (v_lead - v)    1) match the leader's speed
              + min(k_gap * e,          2) plus a bit faster if the gap is too
                    v_close_max)           big (or slower if too small) ...
                                           ... but never more than
                                           v_close_max faster: no sprinting
    v_acc = min(v_acc, cruise)          3) never above the set speed

  Why each piece (this is the "justify your design" part of the tutorial):
  * (v_lead - v) is how fast the gap changes. If it is negative the gap is
    closing, and the follower slows down IN PROPORTION to that closing speed
    - before the gap is actually small. With k_rel = 1 the term simply
    becomes "drive at the leader's speed".
  * k_gap * e slowly removes any gap error. Its cap v_close_max makes the
    follower close a big gap smoothly instead of aggressively.
  * cruise is the driver's set speed: with no one close ahead, the follower
    settles at cruise, a safe steady speed.
  * At steady state: v = v_lead and gap = d0 + h * v_lead (e = 0).
    With the defaults (d0 = 0.6 m, h = 1 s) and a leader at 0.5 m/s, the
    follower settles 1.1 m behind the leader's rear bumper.

============================================================================
SAFETY LAYERS ON TOP (these ALWAYS win over the law above)
============================================================================
1. Collision speed limit v_safe. The law above is about comfort; this is
   about never crashing. v_safe is the fastest speed from which I can still
   stop at least min_gap behind the leader, assuming the WORST case: the
   leader slams on the brakes right now, I need `reaction_time` before I
   start braking, and then I brake with max_decel:
         my stopping distance        <=  free road + leader's stopping distance
       v*t_r + v^2/(2*b)             <=  gap - min_gap + v_lead^2/(2*b_lead)
   Solving that quadratic for v gives v_safe (see safe_speed()).
2. Traffic lights (Task 3). traffic_rules.TrafficLights can lower the speed
   further (red ahead) and the spacing law can never push the car through a
   light that isn't green. If the car is already committed on a light that is
   about to change, it may speed up to clear it - but never above v_safe.
3. Leader timeout. If the leader's odometry is older than leader_timeout, we
   assume it stopped where we saw it last (worst case) and slow down to
   timeout_velocity (default 0 = stop and wait).

============================================================================
SMOOTHNESS
============================================================================
* SpeedRamp: the speed reference may change by at most max_accel (up) or
  max_decel (down) per second, so commands never jump. ONLY a hard limit
  (collision or red light) may brake harder, up to emergency_decel, and only
  when the normal ramp would be too slow.
* SpeedPI: the SVEA (and its simulator) only reaches ~80% of the speed you
  command (sim_svea.py divides by PERC_TO_LLI_COEFF = 1.27). A small PI loop
  on the MEASURED speed fixes that, exactly like eco_drive.py in Tutorial 2.
"""

import math                                     # sqrt, inf, nan
from dataclasses import dataclass, fields       # a neat container for parameters
from typing import Optional                     # type hint "this may be None"

import numpy as np                              # clip, linspace, min over arrays

# The light rule and the car's size come from the shared traffic_rules module
# (the same rule the Tutorial 2 eco-drive car uses).
from custom_svea_examples.traffic_rules import CarSize, TrafficLights


# ==========================================================================
# 1. PARAMETERS
# ==========================================================================
# Every number the controller uses lives here, with its unit and meaning.
# The ROS node declares one rx.Parameter per field (same name), so you can
# tune everything from the launch file without touching the code - as the
# tutorial asks ("treat gains and thresholds as tunable rx.Parameters").

@dataclass
class AccParams:
    # --- speed limits (already in the starter file) -------------------------
    cruise_velocity: float = 0.6     # [m/s] set speed: what we drive when nobody is close ahead
    max_velocity: float = 1.0        # [m/s] absolute top speed, never exceeded
    max_accel: float = 0.4           # [m/s^2] comfortable speed-up (ramp limit)
    max_decel: float = 0.8           # [m/s^2] comfortable braking (ramp limit)
    leader_timeout: float = 1.0      # [s] no leader odometry for this long = leader lost

    # --- the spacing law (our design choices, see the docstring above) -----
    standstill_gap: float = 0.6      # [m] d0: bumper-to-bumper gap when both cars stand still
    time_headway: float = 1.0        # [s] h: extra gap per m/s of my own speed
    k_gap: float = 0.5               # [1/s] how quickly a gap error is removed
                                     #       (gap settles in ~ (1 + k_gap*h)/k_gap = 3 s)
    k_rel: float = 1.0               # [-] how strongly we match the leader's speed
    max_closing_speed: float = 0.3   # [m/s] at most this much faster than the leader when
                                     #       closing a big gap ("smoothly, not aggressively")

    # --- hard safety (collision limit) --------------------------------------
    min_gap: float = 0.3             # [m] the car must always be able to stop this far back
    reaction_time: float = 0.3       # [s] delay before braking starts (odometry + 20 Hz loop + ESC)
    leader_max_decel: float = 2.0    # [m/s^2] worst-case braking of the leader (the sim's ESC
                                     #         can brake ~2 m/s^2, see bicycle.py ACCEL_MAX)
    emergency_decel: float = 2.0     # [m/s^2] harder braking, ONLY to avoid a crash or a red light

    # --- what to do if the leader disappears --------------------------------
    timeout_velocity: float = 0.0    # [m/s] speed while the leader is lost (0 = stop: safest)

    @classmethod
    def names(cls):
        """List of all field names - the ROS node uses it to copy its
        rx.Parameters into an AccParams in one loop."""
        return [f.name for f in fields(cls)]


# ==========================================================================
# 2. THE CONTROL LAW AND THE COLLISION LIMIT (pure functions)
# ==========================================================================

def desired_gap(v_ego, p: AccParams):
    """Gap the follower wants at its current speed [m]:  d_des = d0 + h * v."""
    # max(v_ego, 0): odometry noise can report a tiny negative speed at
    # standstill; that must not shrink the desired gap below d0.
    return p.standstill_gap + p.time_headway * max(v_ego, 0.0)


def spacing_speed(gap, v_ego, v_lead, p: AccParams):
    """The ACC law: the speed that keeps the desired gap (see the docstring).

    gap     free road to the leader's rear bumper [m]
    v_ego   my measured speed [m/s]
    v_lead  the leader's measured speed [m/s]
    """
    # Gap error: positive = I am too far back, negative = I am too close.
    e = gap - desired_gap(v_ego, p)

    # Gap correction, capped from ABOVE only: closing a big gap is limited to
    # max_closing_speed, but backing off when too close is NOT capped
    # (being too close is a safety issue, so we may slow down as much as needed).
    correction = min(p.k_gap * e, p.max_closing_speed)

    # Relative-speed term: (v_lead - v_ego) < 0 means the gap is closing, so
    # this term pulls my speed down by the closing speed (times k_rel).
    v = v_ego + p.k_rel * (v_lead - v_ego) + correction

    # Never above the set speed (this is what makes the follower "cruise"
    # when the leader is far ahead or faster than cruise).
    return min(v, p.cruise_velocity)


def safe_speed(gap, v_lead, p: AccParams):
    """Fastest speed from which the follower can still stop min_gap behind
    the leader, even if the leader brakes as hard as it can right now.

    Solve   v*t_r + v^2/(2b) = room     for v >= 0, where
            room = gap - min_gap + v_lead^2 / (2*b_lead)
    (room = the road I may use for stopping: the free gap minus the margin,
     plus the distance the leader itself still rolls while it brakes).
    Multiply by 2b:  v^2 + 2b*t_r*v - 2b*room = 0
    Positive root:   v = b * (-t_r + sqrt(t_r^2 + 2*room/b))
    """
    # Distance the leader still travels while braking at its maximum.
    leader_stop = max(v_lead, 0.0) ** 2 / (2 * p.leader_max_decel)
    room = gap - p.min_gap + leader_stop
    if room <= 0:
        return 0.0                  # already too close: the only safe speed is 0
    b, tr = p.max_decel, p.reaction_time
    return b * (-tr + math.sqrt(tr * tr + 2 * room / b))


# ==========================================================================
# 3. SMOOTHNESS AND SPEED TRACKING
# ==========================================================================

class SpeedRamp:
    """A speed reference that moves toward a target at a limited rate.

    Normal case: at most +max_accel or -max_decel per second, so the command
    never jumps (the tutorial's "respect max_accel / max_decel").
    Hard limit (crash or red light ahead): if braking at max_decel would leave
    us above the hard limit, brake harder - up to emergency_decel.
    Correctness beats comfort.
    """

    def __init__(self, max_accel, max_decel, emergency_decel, v0=0.0):
        self.max_accel = max_accel              # [m/s^2]
        self.max_decel = max_decel              # [m/s^2]
        self.emergency_decel = emergency_decel  # [m/s^2]
        self.v = v0                             # current reference [m/s]

    def step(self, target, dt, hard_cap=math.inf):
        """Move one control step toward `target`.

        Returns (new reference, True if it had to brake harder than max_decel).
        """
        lowest = self.v - self.max_decel * dt       # slowest we may get this step
        highest = self.v + self.max_accel * dt      # fastest we may get this step
        v = min(max(target, lowest), highest)       # clamp the target into that band

        emergency = False
        if v > hard_cap:                            # comfortable braking isn't enough
            # brake as hard as needed to reach the cap, but not harder than
            # the emergency limit (the car can't do more anyway)
            v = max(hard_cap, self.v - self.emergency_decel * dt)
            emergency = True

        self.v = max(v, 0.0)                        # never ask for reverse
        return self.v, emergency


class SpeedPI:
    """Speed reference -> speed command sent to the car.

    The SVEA and its simulator only reach ~1/1.27 = 79% of the commanded
    speed (see sim_svea.PERC_TO_LLI_COEFF). So we compare the MEASURED speed
    with the reference and push the command up until they match:
        cmd = v_ref + kp * error + ki * integral(error)
    Same gains as eco_drive.py (Tutorial 2), which were tested there.
    """

    def __init__(self, kp=0.8, ki=1.0, i_limit=0.5, max_cmd=1.4, stop_below=0.02):
        self.kp = kp                    # proportional gain [-]
        self.ki = ki                    # integral gain [1/s]
        self.i_limit = i_limit          # anti-windup: |integral| <= this [m]
        self.max_cmd = max_cmd          # [m/s] the command may exceed v_max to REACH v_max
        self.stop_below = stop_below    # [m/s] a reference below this means "stand still"
        self.integral = 0.0

    def step(self, v_ref, v, dt):
        if v_ref < self.stop_below:
            # Asked to stand still: send exactly 0 and forget the integral, so
            # the car doesn't creep forward at a red light or behind the leader.
            self.integral = 0.0
            return 0.0
        err = v_ref - v                                     # > 0: too slow
        self.integral = float(np.clip(self.integral + err * dt,
                                      -self.i_limit, self.i_limit))
        cmd = v_ref + self.kp * err + self.ki * self.integral
        return float(np.clip(cmd, 0.0, self.max_cmd))       # forward only


# ==========================================================================
# 4. THE FOLLOWER: everything the ROS node decides, without ROS
# ==========================================================================

class AccFollower:
    """One follower car driving the lap behind a leader.

    How to use it (this is exactly what scripts/acc_follower.py does):
        follower = AccFollower(path, params, car, lights_or_None)
        ...whenever the leader's odometry arrives:
            follower.on_leader(x_lead, y_lead, v_lead, now)
        ...every control step:
            out = follower.step(x, y, v, now, dt)
            out['v_ref']   -> speed reference (then SpeedPI -> command)
            follower.steer_target(v) -> point to steer at (pure pursuit)
    `now` can be any clock in seconds that only moves forward.
    """

    def __init__(self, path, params: AccParams, car: CarSize = CarSize(),
                 lights: Optional[TrafficLights] = None):
        self.path = path                # LapPath: the lap, measured in metres along it
        self.p = params                 # AccParams
        self.car = car                  # bumper offsets (both cars are SVEAs: same size)
        self.lights = lights            # None = ignore lights (Tasks 1 and 2)
        self.ramp = SpeedRamp(params.max_accel, params.max_decel, params.emergency_decel)
        self.s = None                   # my position along the lap [m] (keeps growing every lap)
        self.leader = None              # last leader fix: dict(s=..., v=..., stamp=...)

    # -- input: the leader's odometry -----------------------------------------

    def on_leader(self, x, y, v, now):
        """Store where the leader is (as a position along the lap), its
        speed, and WHEN we heard from it (for the timeout)."""
        prev = self.leader
        # If the last fix is recent, search near it (fast, and can't jump to
        # another leg of the lap). If it is old or missing, search the whole lap.
        recent = prev is not None and now - prev['stamp'] < self.p.leader_timeout
        s = self.path.track(x, y, prev['s'] if recent else None)
        self.leader = dict(s=s, v=float(v), stamp=now)

    # -- geometry ---------------------------------------------------------------

    def gap(self):
        """Free road from my front bumper to the leader's rear bumper [m],
        measured along the lap. Negative means the cars overlap (a crash).

        Both positions are "centre of the car" positions along the lap.
        On a closed lap, "how far ahead is the leader" is the distance going
        FORWARD, i.e. modulo the lap length. The small `margin` handles the
        one ambiguous case: a leader just BEHIND my centre (overlapping) must
        give a small negative gap, not "almost a whole lap ahead".
        """
        L = self.path.length                    # lap length [m]
        length = self.car.length                # car length, bumper to bumper [m]
        margin = length + 0.5
        centre_dist = (self.leader['s'] - self.s + margin) % L - margin
        # centre-to-centre minus (my front half + leader's rear half) = bumper gap
        return centre_dist - length

    def steer_target(self, v, Lfc=0.6, k=0.1):
        """Point on the lap to steer toward (pure pursuit look-ahead).

        Same idea as eco_drive.py: look Lfc + k*v metres ahead along the
        smooth lap (Lfc and k are PurePursuitController's defaults)."""
        x, y = self.path.xy(self.s + Lfc + k * max(v, 0.0))
        return float(x), float(y)

    # -- the decision, every control step ---------------------------------------

    def step(self, x, y, v, now, dt):
        """Decide the speed reference for this step.

        x, y, v   my position [m] and measured speed [m/s]
        now, dt   clock [s] and time since the last step [s]
        Returns a dict with 'v_ref' (what to drive) and values worth plotting.
        """
        p = self.p
        self.s = self.path.track(x, y, self.s)      # where am I along the lap?

        # Everything we may want to publish / plot; filled in below.
        out = dict(gap=math.nan, desired_gap=desired_gap(v, p), v_lead=math.nan,
                   v_acc=math.nan, v_safe=math.inf, light_mode=None, emergency=False)

        # ---- 1. spacing to the leader (Task 1) --------------------------------
        if self.leader is None:
            # Never heard from the leader (e.g. launch order): we don't know
            # what is in front of us, so drive at the fallback speed (0 = wait).
            mode, v_acc, v_safe = "waiting for leader", p.timeout_velocity, math.inf
        else:
            gap = self.gap()
            lost = now - self.leader['stamp'] > p.leader_timeout
            # Leader lost: assume the worst - it stopped where we last saw it.
            v_lead = 0.0 if lost else self.leader['v']
            v_safe = safe_speed(gap, v_lead, p)               # hard collision limit
            if lost:
                mode, v_acc = "leader lost", min(p.timeout_velocity, p.cruise_velocity)
            else:
                v_acc = spacing_speed(gap, v, v_lead, p)      # the ACC law
                # just for the status display: is the leader shaping our speed?
                mode = "cruise" if v_acc >= p.cruise_velocity - 1e-9 else "follow"
            if v_safe < v_acc:
                mode = "collision limit"                      # safety overrides comfort
            out.update(gap=gap, v_lead=v_lead, v_acc=v_acc, v_safe=v_safe)

        # Corners: LapPath knows the highest speed per corner (sideways grip).
        # Look 1 m ahead so we are already slow when the corner starts.
        s_ahead = self.s + np.linspace(0.0, 1.0, 11)
        v_corner = float(np.min(self.path.speed_limit(s_ahead)))

        # The speed we would like: the slowest of all limits, within [0, max].
        target = float(np.clip(min(v_acc, v_safe, v_corner), 0.0, p.max_velocity))
        hard_cap = v_safe           # limits that may trigger emergency braking

        # ---- 2. traffic lights (Task 3): they WIN over the spacing law --------
        if self.lights is not None:
            # TrafficLights.limit() looks at the lights ahead and returns:
            #   mode "stop"  -> a lower speed so we stop before the stop line
            #   mode "clear" -> we are committed on a light that will change:
            #                   drive faster to get off it in time
            #   mode None    -> lights don't care, speed unchanged
            v_light, light_mode = self.lights.limit(self.s, v, target, now)
            if light_mode == "stop":
                target = v_light                  # lower than the ACC wanted
                hard_cap = min(hard_cap, v_light) # and may brake hard if needed
                mode = "stop for light"
            elif light_mode == "clear":
                # speed up to clear the light - but NEVER into the leader
                target = min(v_light, v_safe, p.max_velocity)
                mode = "clear the light"
            out['light_mode'] = light_mode

        # ---- 3. smooth it -----------------------------------------------------
        # Ramp toward the target at max_accel / max_decel; only hard limits
        # (collision, red light) may brake harder.
        v_ref, emergency = self.ramp.step(target, dt, hard_cap)
        if emergency:
            mode += " (hard braking)"
        out.update(v_ref=v_ref, target=target, mode=mode, emergency=emergency, s=self.s)
        return out

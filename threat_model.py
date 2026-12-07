"""
threat_model.py -- the sensor-tampering threat model and the burst generator.

See THREAT_MODEL.md for the prose version. In short, per classified window (128 samples, 2.56 s):

    * ONE burst of exactly L consecutive samples (burst_len), anywhere inside the window;
    * on at most C axes (max_channels) of ONE sensor (acc or gyro) -- one tampered sensor;
      with mix_sensors=True: any C of the 6 axes, accelerometer and gyroscope mixed;
    * additive noise  eta = clip( gamma * sigma_c * S(alpha, beta),  -A * sigma_c,  +A * sigma_c )
      with S(alpha, beta) standard alpha-stable (Nolan S1 / scipy levy_stable, zero location; alpha = 2
      is Gaussian with variance 2 and beta has no effect), sigma_c the training-subject std of channel c,
      gamma the stable scale and A (amp) the hard amplitude bound. Clipping makes every burst bounded:
      |eta| <= A sigma_c;
    * alpha in `alphas`, beta in `betas` (skewness, default symmetric), gamma in `gammas`
      (the attacker may only choose from these sets);
    * at most Q (queries) score queries to the deployed pipeline per window.

A *candidate* is one fully specified burst for every window of a batch (dict of arrays, length N):

    chset  (N,)       index into tm.channel_options()  (sensor + axis subset)
    start  (N,)       burst start inside the window, 0 .. 128 - L
    a_idx  (N,)       index into tm.alphas
    g_idx  (N,)       index into tm.gammas
    V, W   (N, 3, L)  the Chambers-Mallows-Stuck variates (U(-pi/2, pi/2), Exp(1)) = the noise realisation;
                      noise slot i goes to the i-th entry of the channel option's slot_chan
    b_idx  (N,)       index into tm.betas (drawn last, so beta = 0 runs reproduce the older results exactly)

Keeping (V, W) instead of the noise itself means changing alpha/gamma re-shapes the SAME realisation
(common random numbers), exactly like perturb_data.py.
"""
import itertools
from dataclasses import asdict, dataclass, field

import numpy as np

from raw_windows import SENSORS, WINDOW

AXES = ["X", "Y", "Z"]

# Groups of candidate coordinates an attacker may control (used for the ablations in attacks.py)
CONTROL_GROUPS = {"placement": ("chset", "start"), "dist": ("a_idx", "g_idx", "b_idx"), "noise": ("V", "W")}


@dataclass(frozen=True)
class ThreatModel:
    burst_len: int = 25                                    # L: samples per burst (25 = 0.5 s); one burst per window
    amp: float = 3.0                                       # A: |noise| <= A * sigma_c on every perturbed sample
    max_channels: int = 2                                  # C: at most C axes of one sensor
    queries: int = 100                                     # Q: score queries per window
    alphas: tuple = (1.2, 1.5, 1.8, 2.0)                   # allowed stability indices (2.0 = Gaussian)
    gammas: tuple = (0.25, 0.5, 1.0, 2.0)                  # allowed stable scales, in units of sigma_c
    sensors: tuple = ("acc", "gyro")
    betas: tuple = (0.0,)                                  # allowed skewness values in [-1, 1] (0 = symmetric)
    mix_sensors: bool = False                              # True: the C axes may mix accelerometer and gyroscope
    window: int = field(default=WINDOW, repr=False)

    def __post_init__(self):
        assert 1 <= self.burst_len <= self.window
        assert all(0 < a <= 2 and a != 1 for a in self.alphas), "alpha = 1 (beta != 0 case) not supported"
        assert 1 <= self.max_channels <= 3 and self.amp > 0 and self.queries >= 1
        assert all(-1 <= b <= 1 for b in self.betas)

    def channel_options(self):
        """[(slot_chan (3,) int, name)]: channel (0..5) fed by each of the 3 noise slots, -1 = unused.
        One sensor: slot i -> axis i of that sensor (as before), e.g. acc_XZ -> [0, -1, 2].
        mix_sensors: the chosen channels in order, e.g. acc_X+gyro_Y -> [0, 4, -1]; single-sensor subsets
        are listed first and keep the one-sensor layout, so their noise is identical in both settings."""
        out = []
        for s in self.sensors:
            si = SENSORS.index(s)
            for k in range(1, self.max_channels + 1):
                for combo in itertools.combinations(range(3), k):
                    sc = -np.ones(3, int); sc[list(combo)] = si * 3 + np.array(combo)
                    out.append((sc, f"{s}_{''.join(AXES[c] for c in combo)}"))
        if self.mix_sensors:
            chans = [SENSORS.index(s) * 3 + a for s in self.sensors for a in range(3)]
            for k in range(2, self.max_channels + 1):
                for combo in itertools.combinations(chans, k):
                    if len({c // 3 for c in combo}) < 2:
                        continue                                        # single-sensor: listed above
                    sc = -np.ones(3, int); sc[:k] = combo
                    out.append((sc, "+".join(f"{SENSORS[c // 3]}_{AXES[c % 3]}" for c in combo)))
        return out

    def tag(self):
        a = "-".join(f"{x:g}" for x in self.alphas)
        g = "-".join(f"{x:g}" for x in self.gammas)
        t = f"L{self.burst_len}_A{self.amp:g}_C{self.max_channels}_Q{self.queries}_a{a}_g{g}"
        if tuple(self.betas) != (0.0,):
            t += "_b" + ",".join(f"{x:g}".replace("-", "m") for x in self.betas)
        if self.mix_sensors:
            t += "_mix"
        return t

    def as_dict(self):
        d = asdict(self)
        d.pop("window")
        d["alphas"] = "-".join(f"{x:g}" for x in self.alphas)
        d["gammas"] = "-".join(f"{x:g}" for x in self.gammas)
        d["sensors"] = "-".join(self.sensors)
        d["betas"] = ",".join(f"{x:g}" for x in self.betas)
        return d


# ---------------------------------------------------------------------------
# alpha-stable noise (Chambers-Mallows-Stuck, beta = 0, unit scale, Nolan S1)
# ---------------------------------------------------------------------------
def cms_symmetric(V, W, alpha):
    """V ~ U(-pi/2, pi/2), W ~ Exp(1), alpha broadcastable -> S(alpha, 0; 1, 0)."""
    return np.sin(alpha * V) / np.cos(V) ** (1 / alpha) * (np.cos(V - alpha * V) / W) ** ((1 - alpha) / alpha)


def cms(V, W, alpha, beta):
    """General Chambers-Mallows-Stuck, alpha != 1 -> S(alpha, beta; 1, 0) in Nolan's S1 parameterisation
    (= scipy.stats.levy_stable). alpha, beta broadcastable. Zero location: mean 0 for alpha > 1."""
    beta = np.asarray(beta, float)
    if not np.any(beta):
        return cms_symmetric(V, W, alpha)
    t = beta * np.tan(np.pi * alpha / 2)
    B = np.arctan(t) / alpha
    S = (1 + t ** 2) ** (1 / (2 * alpha))
    return (S * np.sin(alpha * (V + B)) / np.cos(V) ** (1 / alpha)
            * (np.cos(V - alpha * (V + B)) / W) ** ((1 - alpha) / alpha))


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------
def _fresh(tm, n, rng, keys):
    L = tm.burst_len
    gen = {"chset": lambda: rng.integers(0, len(tm.channel_options()), n),
           "start": lambda: rng.integers(0, tm.window - L + 1, n),
           "a_idx": lambda: rng.integers(0, len(tm.alphas), n),
           "g_idx": lambda: rng.integers(0, len(tm.gammas), n),
           "V": lambda: rng.uniform(-np.pi / 2, np.pi / 2, (n, 3, L)),
           "W": lambda: rng.exponential(1.0, (n, 3, L)),
           "b_idx": lambda: rng.integers(0, len(tm.betas), n)}
    return {k: gen[k]() for k in keys}


CAND_KEYS = ("chset", "start", "a_idx", "g_idx", "V", "W", "b_idx")


def random_candidates(tm, n, rng):
    """Random corruption: every coordinate drawn uniformly from what the threat model allows."""
    return _fresh(tm, n, rng, CAND_KEYS)


def resample(tm, cand, keys, rng, rows=None):
    """Copy of cand with coordinates `keys` re-drawn uniformly (for the given rows, default all)."""
    out = {k: v.copy() for k, v in cand.items()}
    rows = np.arange(len(cand["start"])) if rows is None else np.asarray(rows)
    for k, v in _fresh(tm, len(rows), rng, keys).items():
        out[k][rows] = v
    return out


def mutate(tm, cand, keys, rng):
    """Local move for the search attack: per window, change ONE controllable coordinate group a little."""
    out = {k: v.copy() for k, v in cand.items()}
    n, L = len(cand["start"]), tm.burst_len
    moves = [k for k in ("chset", "start", "a_idx", "g_idx", "V") if k in keys]
    if "b_idx" in keys and len(tm.betas) > 1:     # only when beta is a real choice (keeps old runs identical)
        moves.append("b_idx")
    which = rng.integers(0, len(moves), n)
    for mi, k in enumerate(moves):
        r = np.flatnonzero(which == mi)
        if not len(r):
            continue
        if k == "start":                       # small shift (half the time) or a jump
            shift = rng.integers(1, max(2, L // 2 + 1), len(r)) * rng.choice([-1, 1], len(r))
            jump = rng.integers(0, tm.window - L + 1, len(r))
            new = np.where(rng.random(len(r)) < 0.5, cand["start"][r] + shift, jump)
            out["start"][r] = np.clip(new, 0, tm.window - L)
        elif k == "V":                         # new noise realisation
            out["V"][r] = rng.uniform(-np.pi / 2, np.pi / 2, (len(r), 3, L))
            out["W"][r] = rng.exponential(1.0, (len(r), 3, L))
        else:                                  # categorical: any other allowed value
            size = {"chset": len(tm.channel_options()), "a_idx": len(tm.alphas), "g_idx": len(tm.gammas),
                    "b_idx": len(tm.betas)}[k]
            if size > 1:
                out[k][r] = (cand[k][r] + rng.integers(1, size, len(r))) % size
    return out


def take(cand, rows):
    return {k: v[rows] for k, v in cand.items()}


def put(cand, rows, sub):
    for k in cand:
        cand[k][rows] = sub[k]


# ---------------------------------------------------------------------------
# Applying a candidate to raw windows
# ---------------------------------------------------------------------------
def burst_noise(tm, cand, sigma):
    """(N, 3, L) additive noise per noise slot, and slot_chan (N, 3): the channel each slot feeds
    (-1 = unused slot; its noise is zero and it is mapped to channel 0 only to keep indices valid)."""
    opts = tm.channel_options()
    slot = np.stack([opts[i][0] for i in cand["chset"]])                           # (N, 3)
    used = slot >= 0
    chan = np.where(used, slot, 0)
    sig = np.asarray(sigma)[chan]                                                   # (N, 3)
    alpha = np.asarray(tm.alphas)[cand["a_idx"]][:, None, None]
    gamma = np.asarray(tm.gammas)[cand["g_idx"]][:, None, None]
    b_idx = cand["b_idx"] if "b_idx" in cand else np.zeros(len(cand["start"]), int)
    beta = np.asarray(tm.betas)[b_idx][:, None, None]
    s = cms(cand["V"], cand["W"], alpha, beta)
    eta = np.clip(gamma * sig[:, :, None] * s, -tm.amp * sig[:, :, None], tm.amp * sig[:, :, None])
    return eta * used[:, :, None], chan


def apply_bursts(tm, X, cand, sigma):
    """Raw windows (N, 6, T) + one burst each -> perturbed raw windows (new array)."""
    eta, chan = burst_noise(tm, cand, sigma)
    n = len(X)
    idx = (np.broadcast_to(np.arange(n)[:, None, None], eta.shape),
           np.broadcast_to(chan[:, :, None], eta.shape),
           np.broadcast_to((cand["start"][:, None] + np.arange(tm.burst_len))[:, None, :], eta.shape))
    Xp = np.array(X, dtype=np.float32, copy=True)
    np.add.at(Xp, idx, eta.astype(np.float32))          # add.at: unused slots share channel 0 (with zero noise)
    return Xp


def describe(tm, cand):
    """Per-window human-readable burst parameters (for the results tables)."""
    opts = tm.channel_options()
    b_idx = cand["b_idx"] if "b_idx" in cand else np.zeros(len(cand["start"]), int)
    return dict(channels=np.array([opts[i][1] for i in cand["chset"]]), burst_start=cand["start"],
                alpha=np.asarray(tm.alphas)[cand["a_idx"]], gamma=np.asarray(tm.gammas)[cand["g_idx"]],
                beta=np.asarray(tm.betas)[b_idx])

# Threat model: short, bounded impulsive bursts on a phone's motion sensors

This document specifies the attack studied in this project. It defines what the attacker may change, how much they may change it, and what they may observe. The defaults below are those in `threat_model.py` (`ThreatModel()`). The sweeps in `run_attacks.py` vary one limit at a time around them.

## System under attack

A deployed activity classifier (12 HAPT activities) reads the phone's accelerometer and gyroscope (3 axes each, 50 Hz). Every 2.56 s window (128 samples, 50 % overlap) goes through the following steps:

```
raw window ─► median filter (kernel k) ─► 20 Hz low-pass ─► standardise ─► classifier ─► label
```

- `k = 3` matches the original UCI preprocessing. This is the **undefended baseline**, which already contains a weak median filter.
- `k = 1` means no median filter.
- Larger `k` is the **defense**.

There are two classifiers (`models.py`), each with tens of thousands of parameters:

- a 3-layer 1D-CNN;
- a 2-layer GRU.

Both are trained on clean data from the 21 official UCI training subjects. They are attacked on the 9 held-out test subjects (subject-separated).

## Attacker

The attacker is a **tampering device** that can add interference to the sensor signal *before* any preprocessing, for example electromagnetic or acoustic injection into a MEMS sensor, or a compromised sensor driver. They cannot change the model, the preprocessing or the training data. The attack is evasion at inference time, not poisoning.

### What the attacker controls, per window

| Limit | Symbol | Default | Swept |
|---|---|---|---|
| Bursts per window | – | 1 | – |
| Burst duration | L | 25 samples (0.5 s, ≈ 20 % of the window) | 12, 25, 50 |
| Affected channels | C | ≤ 2 axes, all of **one** sensor (acc *or* gyro) | 1, 2, 3 |
| Maximum amplitude | A | \|η\| ≤ 3 σ_c on every sample | 1, 2, 3, 6 |
| Noise family | – | symmetric α-stable, α ∈ {1.2, 1.5, 1.8, 2.0} | one α at a time |
| Noise scale | γ | γ ∈ {0.25, 0.5, 1, 2} σ_c | – |
| Model queries | Q | 100 per window | curve over 1…Q |

Inside the burst, each attacked axis c receives

```
η = clip( γ · σ_c · S(α, 0),  −A·σ_c,  +A·σ_c )
```

- `S(α, 0)` is a standard symmetric α-stable variable (Nolan S1, the same convention as `scipy.stats.levy_stable`). α = 2 is Gaussian with variance 2.
- `σ_c` is the standard deviation of channel c over all **training-subject** recordings: acc ≈ 0.37–0.40 g, gyro ≈ 0.35–0.58 rad/s.

The clip is what makes the perturbation **bounded**. The amplitude limit is identical for Gaussian and heavy-tailed noise, so they can be compared at equal maximum amplitude. A heavier tail (smaller α) puts more of the burst's samples near the bound.

The attacker chooses:

- **placement:** which sensor and axes, and where in the window the burst starts;
- **distribution parameters:** α and γ;
- *(in the `full` mode)* **the noise realisation:** which of the infinitely many random draws they replay.

### What the attacker observes

The setting is a score-based black box. Each query returns the deployed pipeline's class probabilities for a perturbed window. The attacker has at most Q queries per window, and only windows that the system classifies correctly on clean input are attacked. The objective is untargeted: the attacker minimises `p_true − max_{j≠true} p_j` and succeeds when it becomes negative, i.e. when the label flips.

## Attackers compared (`run_attacks.py`)

All attackers use the same random burst as their first query, so every curve starts at random corruption (*paired* comparison).

| Name | What it is |
|---|---|
| **random-1** | One random burst inside the threat model: random corruption, what nature would do. |
| **random-Q** | Best of Q random bursts: query access, but no strategy. |
| **search-Q** | 20 % random exploration, then local search: mutate one coordinate of the best burst so far, keep it if the margin drops. |

The search runs in four **control modes**. In each mode the attacker may change only the listed coordinates, and everything else stays at the random draw:

- `placement`
- `dist` (α, γ)
- `placement+dist`
- `full` (adds the noise realisation)

The research question: is `search-Q` (and `random-Q`) worse for the classifier than `random-1`, and which of these choices matters most?

## Defense (median filtering)

The test-time median kernel is increased. Two variants are evaluated:

- **test-time only:** the same network, a larger k at test time;
- **retrained:** the network is trained with the same k.

Each variant is attacked by:

1. **random-1**;
2. **transfer**: bursts found against the undefended k = 3 system. The attacker does not know about the defense.
3. **adaptive search-Q**: the attacker queries the defended system.

Clean accuracy is reported alongside, because median filtering also removes some real signal.

## Extensions (`run_attacks.py` experiments `beta`, `mixed`, `label`, `targeted`)

| Experiment | Change to the threat model or attacker |
|---|---|
| `beta` | Skewed noise, S(α, β) with β ≠ 0. Two settings: a fixed β ∈ {−1, −0.5, 0.5, 1}, or β ∈ {−1, …, 1} as one more attacker choice. Skewed noise has a median far from zero, so after clipping part of it acts like a constant **offset** on the axis, not just noise. |
| `mixed` | The C axes may mix accelerometer and gyroscope (e.g. `acc_X+gyro_Z`): a tampering device that disturbs both sensors at once. Single-sensor subsets stay available, so the attacker is never weaker than in the default setting. |
| `label` | **Label-only (decision-based) attackers.** Each query returns only the predicted label. <br>• **Random search over Q queries** needs only labels, so `random-Q` is also the label-only random attacker. <br>• `label-ts`: class-conditional Thompson sampling. Across the windows it attacks, the attacker learns which channel set, start position, α, γ and β tend to flip each activity. The windows are attacked in parallel, so the attacker learns online. <br>• `surrogate`: the attacker trains its own model, either the same architecture with another seed or another architecture. It searches with full scores against its own model, then sends **one** burst to the real system. |
| `targeted` | The attacker wants a **specific** wrong label, one of the 6 basic activities, e.g. "make the phone say WALKING". The margin becomes `max_{j≠t} p_j − p_t`; success means the prediction equals the target. Only windows of other classes that are correctly classified are attacked. |

## Stream-level variant (`stream_attack.py`)

Here the attack is one coherent modification of the recording:

- The test recordings are cut into consecutive 128-sample **blocks**, aligned with every other window.
- The attacker writes **one burst per block**, so the budget is one burst per 2.56 s of signal. All other limits are as above.
- **Every** window is classified:
  - *home* windows coincide with a block and contain exactly its burst;
  - *straddling* windows cover the second half of one block and the first half of the next, so they may contain parts of two bursts.
- Q queries per block. One query classifies the windows that overlap the block.

The attacker minimises the summed margin of all windows the burst touches. Three variants are compared:

- **random-1, random-Q and search-Q**, run in the stream;
- **window-transfer:** bursts found by the per-window attack on home windows, written into the stream as they are.

`schedule.csv.gz` lists every burst actually written into each recording (sample positions in the raw files).

## Simplifications and known limitations

- **Per-window evaluation.** `run_attacks.py` attacks each 2.56 s window independently, while real windows overlap by 50 %. `stream_attack.py` removes this simplification; see the next section.
- **Choosing the realisation.** In `full` mode the attacker can pick the realisation by querying. A physical attacker could do this only if they can replay a recorded waveform. `placement+dist` is the stricter "configure a noise generator" attacker.
- **Score access.** The main experiments let the attacker see class probabilities. The `label` experiment measures how much of the damage survives with labels only.
- **Burst timing.** Bursts are placed independently per window. There is no model of when real interference occurs, so its arrival statistics are not realistic.

"""
subject_bootstrap.py -- confidence intervals over test subjects, for ASR and for paired ASR differences.

The noise-draw intervals (replicates.mean_ci) treat the 9 test subjects as fixed. Here the subjects are resampled with
replacement (B times); in each resample the ASR of every config x draw x training seed is recomputed from the pooled
windows of the resampled subjects and then averaged, exactly as in the report. For a difference, both sides use the SAME
resampled subjects. The percentile limits are widened around the estimate by t(0.975, n-1) / z(0.975) * sqrt(n / (n-1)),
because a plain percentile bootstrap is too narrow with n = 9.

Training seeds are averaged, not resampled (3 are too few): seed_sd gives the SD between seeds of the same quantity.

    b = Boot(rows)                       rows: long table with user, flip, cc and the columns used below
    b.asr(mask)                          dict(est, lo, hi, seed_sd, pos)
    b.diff(mask_a, mask_b)               the same for ASR(a) - ASR(b); pos = subjects with a positive difference
"""
import numpy as np
from scipy.stats import norm, t as student

B = 4000


class Boot:
    def __init__(self, d, unit=("sensor", "axes", "alpha", "beta", "replicate"), seed=0):
        self.d, self.unit = d.reset_index(drop=True), [*unit, "model_seed"]
        self.users = np.sort(d["user"].unique())
        n = len(self.users)
        self.W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B).astype(float)   # B x users
        self.k = student.ppf(0.975, n - 1) / norm.ppf(0.975) * np.sqrt(n / (n - 1))

    def _parts(self, mask):
        g = self.d[mask].groupby([*self.unit, "user"])[["flip", "cc"]].sum().unstack("user", fill_value=0)
        F, C = (g[c].reindex(columns=self.users, fill_value=0).to_numpy(float) for c in ("flip", "cc"))
        return F, C, g.index.get_level_values("model_seed").to_numpy()

    @staticmethod
    def _mean(F, C, W):
        num, den = W @ F.T, W @ C.T                                       # resamples x units
        return 100 * np.nanmean(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), axis=1)

    def _summary(self, parts, signs):
        one, eye = np.ones((1, len(self.users))), np.eye(len(self.users))
        f = lambda W, sel=None: sum(s * self._mean(F if sel is None else F[k == sel], C if sel is None else C[k == sel], W)
                                    for s, (F, C, k) in zip(signs, parts))
        est, boot = f(one)[0], f(self.W)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        seeds = [f(one, s)[0] for s in np.unique(parts[0][2])]
        return dict(est=est, lo=est - self.k * (est - lo), hi=est + self.k * (hi - est), seed_sd=np.std(seeds, ddof=1),
                    pos=int((f(eye) > 0).sum()), n=len(self.users))

    def asr(self, mask):
        r = self._summary([self._parts(mask)], [1])
        return dict(r, lo=max(r["lo"], 0), hi=min(r["hi"], 100))

    def diff(self, a, b):
        return self._summary([self._parts(a), self._parts(b)], [1, -1])

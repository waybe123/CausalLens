"""Binary treatment estimation under user-specified causal assumptions."""

from dataclasses import dataclass
from itertools import combinations
import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold


class CausalGraph(nx.DiGraph):
    def __init__(self, edges=()):
        super().__init__()
        self.add_edges_from(edges)

    def add_edge(self, u, v, **attrs):
        if u == v or (u in self and v in self and nx.has_path(self, v, u)):
            raise ValueError("Cycle")
        super().add_edge(u, v, **attrs)

    def add_edges_from(self, ebunch_to_add, **attrs):
        for u, v, *rest in ebunch_to_add:
            self.add_edge(u, v, **(attrs | (rest[0] if rest else {})))

    def roles(self, t, y):
        a = nx.ancestors(self, t)
        d = nx.descendants(self, t)
        return dict(
            ancestors=a,
            descendants=d,
            common_causes=a & nx.ancestors(self, y),
            mediators=d & nx.ancestors(self, y),
            colliders={v for v in self if self.in_degree(v) > 1},
        )

    def separated(self, t, y, given=(), backdoor=False):
        g = nx.DiGraph(self)
        if backdoor:
            g.remove_edges_from(list(g.out_edges(t)))
        # Moralize only ancestors of query and conditioning variables.
        nodes = {t, y, *given}
        sub = g.subgraph(nodes.union(*(nx.ancestors(g, v) for v in nodes)))
        m = sub.to_undirected()
        for v in sub:
            m.add_edges_from(combinations(sub.predecessors(v), 2))
        m.remove_nodes_from(given)
        return not nx.has_path(m, t, y)

    def adjustment(self, t, y, max_size=4):
        pool = set(self) - nx.descendants(self, t) - {t, y}
        for size in range(max_size + 1):
            for z in combinations(sorted(pool), size):
                if self.separated(t, y, z, True):
                    yield z


@dataclass
class CausalDataset:
    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None = None

    def __post_init__(self):
        self.X, self.t, self.y = [
            np.asarray(z, float) for z in (self.X, self.t, self.y)
        ]
        if (
            self.X.ndim != 2
            or self.t.shape != self.y.shape
            or self.y.shape != (len(self.X),)
        ):
            raise ValueError("Expected matrix and aligned vectors")
        if not np.isfinite(np.c_[self.X, self.t, self.y]).all():
            raise ValueError("Missing or nonfinite observations")
        if set(self.t) != {0, 1}:
            raise ValueError("Both binary arms required")
        self.t = self.t.astype(int)
        if self.groups is not None:
            self.groups = np.asarray(self.groups)
            if len(self.groups) != len(self.t):
                raise ValueError("Group length mismatch")

    @classmethod
    def from_frame(cls, df, treatment, outcome, covariates=None, group=None):
        cols = (
            covariates
            if covariates is not None
            else [k for k in df if k not in (treatment, outcome, group)]
        )
        if treatment in cols or outcome in cols:
            raise ValueError("Target leakage")
        return cls(df[cols], df[treatment], df[outcome], df[group] if group else None)

    @classmethod
    def from_csv(cls, path, *a, **kw):
        return cls.from_frame(pd.read_csv(path), *a, **kw)

    @classmethod
    def from_json(cls, path, *a, **kw):
        return cls.from_frame(pd.read_json(path), *a, **kw)

    def subset(self, i):
        return CausalDataset(
            self.X[i],
            self.t[i],
            self.y[i],
            None if self.groups is None else self.groups[i],
        )


class StructuralCausalModel:
    def __init__(self, n=1000, seed=42, strength=1.0, hidden=0.0):
        rng = np.random.default_rng(seed)
        self.X = rng.normal(size=(n, 3))
        x, z, u = self.X.T
        self.t = rng.binomial(1, expit(strength * (x - 0.5 * z) + hidden * u))
        self.base = x + z + hidden * u + rng.normal(size=n)
        self.noise = rng.normal(size=n)
        self.effect = 2 + 0.6 * x
        self.collider = self.t + u + rng.normal(size=n)

    def intervene(self, t):
        mediator = 0.5 * t + self.noise
        return self.base + mediator + t * (self.effect - 0.5)

    def sample(self):
        return CausalDataset(self.X[:, :2], self.t, self.intervene(self.t))


class PropensityEstimator:
    def __init__(self, method="logistic", clip=0.02):
        if not 0 < clip < 0.5:
            raise ValueError("Invalid clip")
        self.model = {
            "logistic": LogisticRegression(),
            "forest": RandomForestClassifier(random_state=42),
            "boost": GradientBoostingClassifier(random_state=42),
        }[method]
        self.clip = clip

    def fit(self, d):
        self.model.fit(d.X, d.t)
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1].clip(self.clip, 1 - self.clip)

    def diagnostics(self, d):
        p = self.model.predict_proba(d.X)[:, 1]
        arms = [p[d.t == j] for j in [0, 1]]
        lo = max(a.min() for a in arms)
        hi = min(a.max() for a in arms)
        return dict(
            support=[lo, hi],
            outside=float(((p < lo) | (p > hi)).mean()),
            extreme=float(((p < self.clip) | (p > 1 - self.clip)).mean()),
            histograms=[np.histogram(a, 10, (0, 1))[0].tolist() for a in arms],
        )


def balance(d, w):
    arms = [d.t == j for j in [0, 1]]
    diff = np.subtract(*[np.average(d.X[i], axis=0, weights=w[i]) for i in arms[::-1]])
    sd = np.sqrt(sum(d.X[i].var(0) for i in arms) / 2)
    return dict(
        smd=(diff / np.maximum(sd, 1e-12)).tolist(),
        ess=w.sum() ** 2 / (w @ w),
        max_weight=w.max(),
    )


@dataclass
class Effect:
    ate: float
    att: float
    cate: np.ndarray | None = None
    confidence_interval: tuple | None = None


class IPWEstimator:
    def weights(self, d, att=False, stabilized=False):
        p = PropensityEstimator().fit(d).predict(d.X)
        if att:
            return np.where(d.t, 1, p / (1 - p))
        q = d.t.mean()
        return np.where(d.t, 1 / p, 1 / (1 - p)) * (
            np.where(d.t, q, 1 - q) if stabilized else 1.0
        )

    def estimate(self, d):
        def diff(w):
            return np.subtract(
                *[np.average(d.y[d.t == j], weights=w[d.t == j]) for j in (1, 0)]
            )

        return Effect(diff(self.weights(d)), diff(self.weights(d, True)))


class MatchingEstimator:
    def __init__(self, caliper=1.0):
        self.caliper = caliper

    def estimate(self, d):
        p = PropensityEstimator().fit(d).predict(d.X)
        effects = np.full(len(p), np.nan)
        for j in (0, 1):
            idx = np.flatnonzero(d.t == j)
            other = np.flatnonzero(d.t != j)
            other = other[p[other].argsort()]
            pos = p[other].searchsorted(p[idx])
            candidates = other[np.stack([pos - 1, pos], 1).clip(0, len(other) - 1)]
            dist = abs(p[candidates] - p[idx, None])
            best = candidates[np.arange(len(idx)), dist.argmin(1)]
            effects[idx] = np.where(
                dist.min(1) <= self.caliper,
                (2 * j - 1) * (d.y[idx] - d.y[best]),
                np.nan,
            )
        self.matched = np.isfinite(effects).mean()
        if not np.isfinite(effects[d.t == 1]).any():
            raise ValueError("No treated matches")
        return Effect(np.nanmean(effects), np.nanmean(effects[d.t == 1]), effects)


class TLearner:
    def __init__(self, base=None, folds=3):
        self.base = LinearRegression() if base is None else base
        self.folds = folds

    def fit(self, d):
        self.models = [
            clone(self.base).fit(d.X[d.t == j], d.y[d.t == j]) for j in (0, 1)
        ]
        return self

    def predict(self, X):
        return self.models[1].predict(X) - self.models[0].predict(X)

    def splits(self, d):
        cls = StratifiedKFold if d.groups is None else StratifiedGroupKFold
        return cls(self.folds, shuffle=True, random_state=42).split(d.X, d.t, d.groups)

    def estimate(self, d):
        tau = np.empty_like(d.y)
        for a, b in self.splits(d):
            tau[b] = self.fit(d.subset(a)).predict(d.X[b])
        self.fit(d)
        return Effect(tau.mean(), tau[d.t == 1].mean(), tau)


class SLearner(TLearner):
    def fit(self, d):
        self.model = clone(self.base).fit(np.c_[d.X, d.t], d.y)
        return self

    def predict(self, X):
        return self.model.predict(np.c_[X, np.ones(len(X))]) - self.model.predict(
            np.c_[X, np.zeros(len(X))]
        )


class XLearner(TLearner):
    def fit(self, d):
        super().fit(d)
        pseudo = np.where(
            d.t, d.y - self.models[0].predict(d.X), self.models[1].predict(d.X) - d.y
        )
        self.ps = PropensityEstimator().fit(d)
        return super().fit(CausalDataset(d.X, d.t, pseudo))

    def predict(self, X):
        p = self.ps.predict(X)
        return p * self.models[0].predict(X) + (1 - p) * self.models[1].predict(X)


class DoublyRobustEstimator(TLearner):
    def estimate(self, d: CausalDataset) -> Effect:
        mu = np.empty((2, len(d.t)))
        p = np.empty_like(d.y)
        for a, b in self.splits(d):
            train = d.subset(a)
            p[b] = PropensityEstimator().fit(train).predict(d.X[b])
            self.fit(train)
            for j, m in enumerate(self.models):
                mu[j, b] = m.predict(d.X[b])
        self.fit(d)
        tau = mu[1] - mu[0]
        score = tau + d.t * (d.y - mu[1]) / p - (1 - d.t) * (d.y - mu[0]) / (1 - p)
        att = ((d.t - (1 - d.t) * p / (1 - p)) * (d.y - mu[0])).sum() / d.t.sum()
        se = score.std(ddof=1) / np.sqrt(len(score))
        return Effect(
            score.mean(), att, tau, (score.mean() - 1.96 * se, score.mean() + 1.96 * se)
        )


class SensitivityAnalyzer:
    def run(self, d, seed=42, repeats=30):
        rng = np.random.default_rng(seed)

        def ate(data):
            return SLearner().fit(data).predict(data.X).mean()

        n = len(d.y)
        boot = [ate(d.subset(rng.integers(0, n, n))) for _ in range(repeats)]
        return dict(
            bootstrap=np.percentile(boot, [2.5, 97.5]).tolist(),
            placebo=ate(CausalDataset(d.X, rng.permutation(d.t), d.y)),
            subsample=ate(d.subset(rng.choice(n, int(0.8 * n), replace=False))),
            omission=[
                ate(CausalDataset(np.delete(d.X, j, 1), d.t, d.y))
                for j in range(d.X.shape[1])
            ]
            if d.X.shape[1] > 1
            else [],
            hidden=ate(StructuralCausalModel(n, seed, hidden=1.0).sample()),
        )

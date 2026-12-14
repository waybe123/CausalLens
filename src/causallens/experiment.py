from time import perf_counter
from io import BytesIO
from urllib.request import urlopen
import hashlib
import pandas as pd
import numpy as np
from . import (
    CausalDataset,
    StructuralCausalModel,
    SLearner,
    TLearner,
    XLearner,
    MatchingEstimator,
    IPWEstimator,
    DoublyRobustEstimator,
    Effect,
    PropensityEstimator,
    balance,
    SensitivityAnalyzer,
    CausalGraph,
)


def trial():
    with urlopen(
        "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/chickwts.csv",
        timeout=20,
    ) as f:
        raw = f.read()
    if (
        hashlib.sha256(raw).hexdigest()
        != "f723987867327408ac455c37041ad4fb0bab2c7f3f0f18ef2e9e6f49992b8016"
    ):
        raise ValueError("Unexpected dataset checksum")
    df = pd.read_csv(BytesIO(raw))
    df = df[df.feed.isin(["casein", "horsebean"])]
    return CausalDataset(np.ones((len(df), 1)), df.feed == "casein", df.weight)


def compare(d):
    for name, est in [
        ("naive", None),
        ("regression", TLearner()),
        ("matching", MatchingEstimator()),
        ("IPW", IPWEstimator()),
        ("AIPW", DoublyRobustEstimator()),
        ("S", SLearner()),
        ("T", TLearner()),
        ("X", XLearner()),
    ]:
        t = perf_counter()
        if est is None:
            diff = d.y[d.t == 1].mean() - d.y[d.t == 0].mean()
            result = Effect(diff, diff)
        elif name == "regression":
            tau = est.fit(d).predict(d.X)
            result = Effect(tau.mean(), tau[d.t == 1].mean(), tau)
        else:
            result = est.estimate(d)
        yield name, result, (perf_counter() - t) * 1000


def diagnostics(d):
    return dict(
        overlap=PropensityEstimator().fit(d).diagnostics(d),
        before=balance(d, np.ones_like(d.y)),
        after=balance(d, IPWEstimator().weights(d)),
    )


def run(command="benchmark", inputs=(), seed=42):
    d = (
        CausalDataset.from_csv(*inputs)
        if inputs and command != "graph"
        else StructuralCausalModel(seed=seed).sample()
    )
    if command == "simulate":
        return np.c_[d.X, d.t, d.y].tolist()
    if command == "graph":
        g = CausalGraph(
            [tuple(edge.split("->")) for edge in inputs[2:]]
            if inputs
            else [("X", "T"), ("X", "Y"), ("T", "Y")]
        )
        return list(g.adjustment(*(inputs[:2] or ["T", "Y"])))
    if command in ("balance", "inspect"):
        return diagnostics(d)
    if command == "sensitivity":
        return SensitivityAnalyzer().run(d, seed)
    if command in ("estimate", "compare"):
        return [
            dict(name=n, ate=r.ate, att=r.att, ci=r.confidence_interval)
            for n, r, _ in compare(d)
            if command == "compare" or n == "AIPW"
        ]
    rows = []
    for strength in (0.5, 2.5):
        values = {}
        checks = []
        for j in range(20):
            scm = StructuralCausalModel(800, seed + j, strength)
            d = scm.sample()
            checks.append(diagnostics(d))
            for name, r, ms in compare(d):
                item = dict(
                    ate=r.ate,
                    att=r.att,
                    error=r.ate - scm.effect.mean(),
                    att_error=r.att - scm.effect[d.t == 1].mean(),
                    ms=ms,
                )
                if r.cate is not None and name != "matching":
                    item["pehe"] = np.sqrt(np.mean((r.cate - scm.effect) ** 2))
                if r.confidence_interval:
                    lo, hi = r.confidence_interval
                    item["covered"] = int(lo <= 2 <= hi)
                values.setdefault(name, []).append(item)
        for name, v in values.items():
            df = pd.DataFrame(v)
            row = dict(
                name=f"{name} strength {strength}",
                ate=df.ate.mean(),
                bias=df.ate.mean() - 2,
                variance=df.ate.var(),
                rmse=np.sqrt((df.error**2).mean()),
                att_rmse=np.sqrt((df.att_error**2).mean()),
                p50_ms=df.ms.median(),
                runs=v,
            )
            if "pehe" in df:
                row["cate_rmse"] = df.pehe.mean()
            if "covered" in df:
                row.update(coverage=df.covered.mean(), diagnostics=checks)
            rows.append(row)
    for name, r, ms in compare(trial()):
        rows.append(dict(name="Feed trial " + name, ate=r.ate, att=r.att, ms=ms))
    return rows

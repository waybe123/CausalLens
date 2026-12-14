![CausalLens](docs/logo.svg)

# CausalLens

A causal machine learning toolkit featuring causal graph analysis, treatment effect estimation, propensity score methods, doubly robust estimation, and reproducible causal inference benchmarks.

## Install

Python 3.10–3.12 target. Local measurements used CPython 3.12.16 on Windows x64, Intel Core i7-12700H, 16 GB RAM. CPU only. CUDA unverified.

```sh
python -m pip install git+https://github.com/waybe123/CausalLens.git@v1.0.0
causallens --help
causallens benchmark --seed 42
```

## Quick start

```python
from causallens import StructuralCausalModel,DoublyRobustEstimator
data=StructuralCausalModel().sample()
result=DoublyRobustEstimator().estimate(data)
print(result.ate,result.confidence_interval)

```

## Architecture and API

~~~mermaid
flowchart LR
DAG --> Adjustment --> Covariates
Covariates --> Folds --> Propensity
Folds --> Outcomes
Outcomes --> AIPW
Propensity --> AIPW --> Interval
~~~

CausalGraph.separated uses ancestral moralization. adjustment enumerates small sufficient backdoor sets excluding descendants. Users supply the DAG and must exclude unavailable causes. CausalDataset.from_csv(path, treatment, outcome) uses other numeric columns unless covariates are explicit. Use `causallens estimate data.csv T Y`, `causallens graph T Y "X->T" "X->Y"`, `causallens sensitivity` or `causallens balance`.

PropensityEstimator predicts treatment probabilities, with raw overlap diagnostics and clipping to [0.02,0.98]. MatchingEstimator uses nearest scores with replacement. Calipers can change the target population. IPWEstimator normalizes within arms. SLearner fits a joint regression, TLearner separates arms, XLearner combines imputed effect regressions. predict returns conditional contrasts, which can be averaged by subgroup. Cross-fitting uses three stratified folds. AIPW adds inverse-weighted residuals to the predicted contrast. Its iid interval uses the empirical standard error of this score. Group folds do not correct clustered uncertainty.

## Datasets and limitations

StructuralCausalModel uses Gaussian covariates, logistic assignment, a mediator and additive noise. The effect is 2 + 0.6 X₁. We vary logit scale over 20 seeds (42–61), 800 units each. Bias and interval coverage target population ATE 2, RMSE uses sample effects. Reported p50 is estimator fit plus evaluation. Limited overlap destabilizes estimates. Cross-fitting does not repair confounding. Consistency, exchangeability, positivity and suitable nuisance-model convergence are required. Double robustness requires at least one correct nuisance model under regularity conditions. Clipping may introduce bias. Individual counterfactuals are unobserved. Refutations cannot prove causality.

The benchmark downloads checksum-pinned [R datasets chickwts](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/chickwts.html) via Rdatasets (R distribution, GPL-2 or later, data excluded from package). Casein versus horsebean, randomized feed groups, 22 observations. Intercept only, weight in grams. Matching is arbitrary under tied propensities. No ground truth or effect accuracy is claimed. Network test opt-in via RUN_FEED=1. IHDP and discovery deferred.


See [source](src/causallens/__init__.py) for signatures and [examples](examples/demo.py) for a runnable use case.
CLI operations share a deterministic experiment driver. Run `causallens --help` to list commands.

## Reproduction

From a checkout, install `pip install ".[dev]"`, run `pytest --cov=causallens`, then `python benchmarks/run.py`.
See [JSON](benchmarks/results.json) and [CSV](benchmarks/results.csv) for the detailed records.
Timing is sensitive to system load. Results are local experiments.

![Measured results](benchmarks/chart.png)

### Measurements

{'seed': 42, 'device': 'CPU', 'peak_vram_mb': None, 'python': '3.12.16', 'os': 'Windows', 'threads': 20, 'ram_gb': 16.87, 'cpu': 'Intel64 Family 6 Model 154 Stepping 3, GenuineIntel', 'runtime_s': 4.537592399981804, 'peak_ram_mb': 212.7872, 'versions': {'numpy': '2.5.5', 'psutil': '7.2.2', 'matplotlib': '3.11.2', 'causallens': '1.0.0'}}

name|p50_ms|ate|bias|rmse|coverage
---|---|---|---|---|---
naive strength 0.5|0.0551|2.3146|0.31461|0.35485|
regression strength 0.5|2.799|2.0068|0.0067703|0.095581|
matching strength 0.5|3.8336|1.9752|-0.024812|0.11906|
IPW strength 0.5|6.2823|2.0137|0.01371|0.092301|
AIPW strength 0.5|21.354|2.0094|0.0094497|0.094494|0.9
S strength 0.5|8.0826|2.0006|0.0005784|0.09439|
T strength 0.5|12.508|2.008|0.0080261|0.096105|
X strength 0.5|37.572|2.008|0.0080261|0.096105|
naive strength 2.5|0.0587|2.8987|0.8987|0.90953|
regression strength 2.5|2.8788|1.9629|-0.037108|0.1188|
matching strength 2.5|4.7438|2.0553|0.055299|0.38179|
IPW strength 2.5|8.1353|2.1948|0.19484|0.25781|
AIPW strength 2.5|23.787|1.9623|-0.037741|0.13811|1
S strength 2.5|7.8245|1.9629|-0.037121|0.12133|
T strength 2.5|12.644|1.9625|-0.037511|0.11931|
X strength 2.5|39.213|1.9625|-0.037511|0.11931|
Feed trial naive||163.38|||
Feed trial regression||163.38|||
Feed trial matching||173.32|||
Feed trial IPW||163.38|||
Feed trial AIPW||161.75|||
Feed trial S||164.11|||
Feed trial T||164.11|||
Feed trial X||164.11|||

See README for datasets, method and limitations. RAM is cumulative process peak on Windows. GPU memory was not measured.


## License

MIT for original code. Dependencies and external data retain their respective licenses.

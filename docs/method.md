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

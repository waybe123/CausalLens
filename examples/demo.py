from causallens import StructuralCausalModel, DoublyRobustEstimator

data = StructuralCausalModel().sample()
result = DoublyRobustEstimator().estimate(data)
print(result.ate, result.confidence_interval)

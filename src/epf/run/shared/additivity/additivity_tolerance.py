"""How far an explanation's base plus its contributions may stand from its prediction.

The margin of each space the contributions are told in, the transformed one's chosen
to be of the order of the price's.
"""

# Margin of the additivity check, in EUR/MWh: the absolute one of the checks of shap
# 0.52, in `TreeExplainer` and in `DeepExplainer`.
TOLERANCE = 1e-2

# Margin of the additivity in the transformed space, in its units. In EUR/MWh this
# margin is worth its value times the scale of the hour's price, tens of euros, and
# times the derivative of `sinh`, from 1 to 1.5 near zero: the order of the one above.
TRANSFORMED_TOLERANCE = 1e-4

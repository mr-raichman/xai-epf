"""How far an explanation's base plus its contributions may stand from its prediction.

The margin of each space the contributions are told in, the transformed one's chosen
to be of the order of the price's.
"""

# Marge de la comprovació d'additivitat, en EUR/MWh: l'absolut de les comprovacions de
# shap 0.52, a `TreeExplainer` i a `DeepExplainer`.
TOLERANCE = 1e-2

# Marge de l'additivitat a l'espai transformat, en les seves unitats. En EUR/MWh val
# aquest marge per l'escala del preu de l'hora, desenes d'euros, i per la derivada de
# `sinh`, d'1 a 1.5 a prop de zero: l'ordre del de dalt.
TRANSFORMED_TOLERANCE = 1e-4

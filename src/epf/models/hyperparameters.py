"""The values chosen for the fits of the tree, the elastic net and the network.

Each one's ceiling and its patience, and what the code the tree's grid comes from fixes.
"""

# Arbres com a molt d'un ajust amb early stopping, tants que només la paciència l'atura:
# amb els 1000 del codi de Kruse et al. (2022), s'hi aturaven ajustos que encara
# milloraven.
MOST_TREES = 50000

# Rondes sense millorar abans d'aturar un ajust: les d'aquell codi, que la graella de la
# cerca acompanya.
PATIENCE_TREES = 20

# El que aquell codi fixa a cada punt de la graella: la mostra de files es pren a cada
# arbre, i cap fulla no demana un pes mínim, de manera que la mida de les fulles la
# decideix només `min_child_samples`.
SUBSAMPLE_FREQ = 1
MIN_CHILD_WEIGHT = 0

# Sostre d'iteracions del descens de coordenades: el `MaxIter` per defecte de `lasso.m`,
# l'eina amb què Uniejewski et al. (2016) ajusten el seu lasso i cada elastic net.
MAX_ITER = 100000

# Sostre d'èpoques, tantes que només la paciència atura un ajust: amb les 1500 del codi
# de Marcjasz et al. (2023), s'hi aturava un ajust a 1e-5 que encara millorava, i un a
# batch 256 en va fer 41604.
EPOCHS = 100000

# Paciència de l'early stopping, la d'aquell codi, comptada al seu batch: a qualsevol
# batch, la xarxa espera les mateixes actualitzacions dels pesos.
PATIENCE_EPOCHS = 50
PATIENCE_BATCH = 32

"""The network's ceiling, its patience and the space it is searched on."""

# Ceiling of epochs, so many that only the patience stops a fit: with the 1500 of the
# code of Marcjasz et al. (2023), a fit at 1e-5 that was still improving stopped there,
# and one at batch 256 made 41604.
EPOCHS = 100000

# Patience of the early stopping, that of that code, counted at its batch: at any batch,
# the network waits for the same updates of the weights.
PATIENCE_EPOCHS = 50
PATIENCE_BATCH = 32

# Trials of the search at each seed, 100 for the computation, where Marcjasz et al.
# (2023) make 2048, asked in waves of 5, half of the 10 TPE chooses at random before
# using its model, so that the model is updated often. A wave is asked whole when the
# previous one has returned whole, and TPE chooses from the returned trials, so that a
# search makes the same trials however many processes there are.
TRIALS = 100
TRIALS_PER_WAVE = 5

# The space of `Python/nn.py`, the file of the search of the code of Marcjasz et al.
# (2023), without its selectors of input blocks, because the network reads all the
# columns, nor the dropout nor the four L1, switched off in the best trial of each of
# its point studies, and the L1 moreover inside the loss that stops and scores a fit.
LAYERS = 2
# From 64 neurons: no layer of the best 5% of the trials of those studies has fewer, and
# Lago et al. (2021) take out a layer of fewer than 50.
NEURONS = (64, 1024)
# Without sigmoid or tanh, never in that best 5%, nor softmax, through which
# DeepExplainer's explanation does not return the prediction.
ACTIVATIONS = ("relu", "elu", "softplus")
# Up to 1e-2, a decade above that best 5%, as 1e-5 is one below it.
LEARNING_RATE = (1e-5, 1e-2)
# The batch in days, which that code fixes at 32, searched: each seed chooses its own.
BATCHES = (32, 64, 128, 256)

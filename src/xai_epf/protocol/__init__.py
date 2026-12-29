"""The protocol of Trebbien et al. (2023), by which each model is searched and fitted.

Its steps, in order:

1. The matrices of the information set are built, a row a day or an hour. A week with a
   day that lacks something they read is deleted whole, for every model.
2. The weeks left are dealt, by a seed, to training, validation and test, and the
   training loses the days beside a week held out, whose prices look at each other.
3. A family with hyperparameters is searched at each seed: each trial is fitted on the
   training rows and scored on the validation ones, and the best different
   configurations are kept.
4. Each configuration kept, or the only one of a family that is not searched, is fitted
   on the training rows, the validation ones telling the network and the tree when to
   stop, and predicts the test rows.
5. Unless its family is a benchmark, it is explained on the test days, all of them or as
   many of the first as are asked, and the explanation is checked: its base and its
   contributions have to give back the prediction, within a margin.
6. The forecast is scored against the actual price, over all the test rows together.
"""

"""The regression the model fits: scikit-learn's elastic net.

Its answers are the numbers of the line it fits, never the object that fitted it.
"""

import collections

# What an elastic net fitted on a matrix is: one coefficient for each of its columns,
# the constant term, and the iterations of the coordinate descent that fitted it.
_Fit = collections.namedtuple("Fit", "coefficients intercept iterations")


def elastic_net(matrix, target, penalty, mixing, most_iterations):
    """Return the elastic net of `target` on the columns of `matrix`.

    `penalty` weighs the penalty and `mixing` is its share of L1, between 0 and 1;
    the descent makes `most_iterations` at the most.
    """
    from sklearn.linear_model import ElasticNet

    # `lasso.m` stops when the vector of coefficients changes, in L2 norm, less than
    # 1e-4 in relative terms, and scikit-learn when the duality gap does not pass
    # 1e-4 per y·y: the same number of another quantity, scikit-learn's only
    # criterion.
    model = ElasticNet(alpha=penalty, l1_ratio=mixing, max_iter=most_iterations)
    model.fit(matrix, target)
    return _Fit(model.coef_, model.intercept_, int(model.n_iter_))

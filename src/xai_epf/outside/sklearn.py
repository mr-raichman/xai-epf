"""The regression the model fits: scikit-learn's elastic net.

Its answers are the numbers of the line it fits, never the object that fitted it.
"""

import numpy as np

from xai_epf.shared.elastic_net_fit import ElasticNetFit


def elastic_net(
    matrix: np.ndarray,
    target: np.ndarray,
    penalty: float,
    mixing: float,
    most_iterations: int,
) -> ElasticNetFit:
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
    # scikit-learn counts the iterations of each target, and here there is one.
    iterations = np.ravel(model.n_iter_).item()
    return ElasticNetFit(model.coef_, model.intercept_, iterations)

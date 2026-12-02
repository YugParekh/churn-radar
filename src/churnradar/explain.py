import numpy as np


def feature_names(pipe):
    return pipe.named_steps["prep"].get_feature_names_out()


def contributions(pipe, X):
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    matrix = prep.transform(X)
    dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    return dense * clf.coef_[0]


def top_drivers(pipe, X, k=3):
    names = feature_names(pipe)
    contrib = contributions(pipe, X)
    order = np.argsort(contrib, axis=1)[:, ::-1][:, :k]
    return [[names[j] for j in row if contrib[i, j] > 0] for i, row in enumerate(order)]

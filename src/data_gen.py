import numpy as np
from sklearn.model_selection import train_test_split


def make_classification(d, n, u=100, random_seed=None):

    rng = np.random.RandomState(random_seed)

    a = rng.normal(size=d)

    X = rng.uniform(-u, u, size=(n, d))

    # Scale features
    X = X / u

    y = np.where(np.dot(X, a) < 0, -1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        random_state=random_seed,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

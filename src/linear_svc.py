import numpy as np


class LinearSVC:
    def __init__(self, learning_rate=0.01, n_epochs=100,
                 C=1.0, random_state=None):
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.C = C
        self.random_state = random_state

    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)

        n_samples, n_features = X.shape

        # Initialize weights
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=n_features)
        self.b_ = 0.0

        self.losses_ = []

        for _ in range(self.n_epochs):

            # Compute margins for ALL samples
            margins = y * (np.dot(X, self.w_) + self.b_)

            # Identify violated samples
            violations = margins < 1

            # Compute hinge loss
            hinge_loss = np.maximum(0, 1 - margins)

            # Objective function
            loss = (
                0.5 * np.dot(self.w_, self.w_) +
                self.C * np.mean(hinge_loss)
            )
            self.losses_.append(loss)

            # Gradient computation (batch)
            dw = self.w_.copy()
            db = 0.0

            if np.any(violations):
                dw -= self.C * np.mean(
                    (y[violations][:, np.newaxis] * X[violations]),
                    axis=0
                )
                db -= self.C * np.mean(y[violations])

            # Update
            self.w_ -= self.learning_rate * dw
            self.b_ -= self.learning_rate * db

        return self

    def predict(self, X):
        return np.where(np.dot(X, self.w_) + self.b_ >= 0, 1, -1)

import numpy as np
import matplotlib.pyplot as plt
from src.linear_svc import LinearSVC

# Simple separable dataset
X = np.array([
    [2, 3],
    [3, 3],
    [-2, -3],
    [-3, -2]
])

y = np.array([1, 1, -1, -1])

model = LinearSVC(learning_rate=0.001, n_epochs=1000, C=1.0, random_state=1)
model.fit(X, y)

print("Weights:", model.w_)
print("Bias:", model.b_)
print("Predictions:", model.predict(X))
print("True labels:", y)


plt.plot(model.losses_)
plt.title("Loss Convergence")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

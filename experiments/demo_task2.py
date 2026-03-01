import matplotlib.pyplot as plt
from src.data_gen import make_classification

X_train, X_test, y_train, y_test = make_classification(
    d=2,
    n=100,
    u=10,
    random_seed=1
)

plt.figure(figsize=(6,6))
plt.scatter(X_train[:, 0], X_train[:, 1],
            c=y_train, cmap='bwr', edgecolor='k')

plt.title("Generated Linearly Separable Data (d=2, n=100)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.show()

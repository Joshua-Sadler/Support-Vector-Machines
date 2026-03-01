import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

from src.data_gen import make_classification
from src.linear_svc import LinearSVC


# =========================================
# Parameters
# =========================================

dimensions = [10, 50, 100]
samples = [500, 5000, 50000]

results = []


# =========================================
# Run 9 datasets
# =========================================

for d in dimensions:
    for n in samples:

        print(f"Running experiment with d={d}, n={n}")

        X_train, X_test, y_train, y_test = make_classification(
            d=d,
            n=n,
            u=100,
            random_seed=1
        )

        model = LinearSVC(
            learning_rate=0.001,
            n_epochs=50,
            C=1.0,
            random_state=1
        )

        start = time.time()
        model.fit(X_train, y_train)
        end = time.time()

        training_time = end - start

        results.append({
            "d": d,
            "n": n,
            "training_time": training_time,
            "final_loss": model.losses_[-1]
        })

        print(f"Time: {training_time:.4f} seconds")

# Convert to DataFrame
df = pd.DataFrame(results)

print("\nFinal Results:")
print(df)


# =========================================
# GRAPH 1: Training Time vs n
# =========================================

plt.figure()

for d in dimensions:
    subset = df[df["d"] == d]
    plt.plot(
        subset["n"],
        subset["training_time"],
        marker='o',
        label=f"d={d}"
    )

plt.xscale("log")
plt.xlabel("Number of Samples (n)")
plt.ylabel("Training Time (seconds)")
plt.title("Training Time vs Number of Samples")
plt.legend()
plt.grid(True)

plt.show()


# =========================================
# GRAPH 2: Loss Convergence
# =========================================

# Representative large dataset
X_train, X_test, y_train, y_test = make_classification(
    d=100,
    n=50000,
    u=100,
    random_seed=1
)

model = LinearSVC(
    learning_rate=0.001,
    n_epochs=50,
    C=1.0,
    random_state=1
)

model.fit(X_train, y_train)

plt.figure()
plt.plot(model.losses_)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Convergence (d=100, n=50000)")
plt.grid(True)

plt.show()


preds = model.predict(X_train)
print("Training Accuracy:", accuracy_score(y_train, preds))

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import LinearSVC
from src.data_gen import make_classification


# =========================
# SETTINGS
# =========================
dimensions = [10, 50, 100]
samples = [500, 5000, 50000]

results = []


# =========================
# LOOP OVER 9 DATASETS
# =========================
for d in dimensions:
    for n in samples:

        print(f"\nRunning d={d}, n={n}")

        X_train, X_test, y_train, y_test = make_classification(
            d=d,
            n=n,
            random_seed=1
        )

        # -------------------------
        # PRIMAL (dual=False)
        # -------------------------
        start = time.time()

        model_primal = LinearSVC(
            dual=False,        # primal problem
            max_iter=1000,
            random_state=1
        )

        model_primal.fit(X_train, y_train)

        primal_time = time.time() - start

        # -------------------------
        # DUAL (dual=True)
        # -------------------------
        start = time.time()

        model_dual = LinearSVC(
            dual=True,         # dual problem
            max_iter=1000,
            random_state=1
        )

        model_dual.fit(X_train, y_train)

        dual_time = time.time() - start

        # -------------------------
        # Store results
        # -------------------------
        results.append({
            "d": d,
            "n": n,
            "primal_time": primal_time,
            "dual_time": dual_time,
            "primal_iterations": model_primal.n_iter_,
            "dual_iterations": model_dual.n_iter_
        })


# =========================
# RESULTS TABLE
# =========================
df = pd.DataFrame(results)

print("\nFinal Results:")
print(df)


# =========================
# PLOT 1: Training Time Comparison
# =========================
plt.figure()

for d in dimensions:
    subset = df[df["d"] == d]
    plt.plot(subset["n"], subset["primal_time"], marker="o", label=f"Primal d={d}")
    plt.plot(subset["n"], subset["dual_time"], marker="x", linestyle="--", label=f"Dual d={d}")

plt.xscale("log")
plt.xlabel("Number of Samples (n)")
plt.ylabel("Training Time (seconds)")
plt.title("Primal vs Dual Training Time")
plt.legend()
plt.show()


# =========================
# PLOT 2: Iteration Comparison (Convergence Behavior)
# =========================
plt.figure()

for d in dimensions:
    subset = df[df["d"] == d]
    plt.plot(subset["n"], subset["primal_iterations"], marker="o", label=f"Primal d={d}")
    plt.plot(subset["n"], subset["dual_iterations"], marker="x", linestyle="--", label=f"Dual d={d}")

plt.xscale("log")
plt.xlabel("Number of Samples (n)")
plt.ylabel("Number of Iterations")
plt.title("Primal vs Dual Iterations (Convergence)")
plt.legend()
plt.show()

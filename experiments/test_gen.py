from src.data_gen import make_classification
import numpy as np

X_train, X_test, y_train, y_test = make_classification(
    d=2,
    n=100,
    u=10,
    random_seed=1
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("Train labels:", np.unique(y_train))
print("Test labels:", np.unique(y_test))

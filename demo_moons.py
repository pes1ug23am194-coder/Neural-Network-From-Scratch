"""Demo 1: binary classification on the two-moons dataset.

Trains a small MLP end-to-end using only this repo's `nn` package (pure
NumPy -- no TensorFlow/PyTorch/sklearn models) and plots the learned
decision boundary. A curved boundary that correctly separates the two
moons is a quick visual sanity check that the from-scratch backprop is
actually learning a non-linear function, not just memorizing.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nn import Dense, ReLU, SigmoidBinaryCrossEntropy, Adam, Sequential
from utils import make_moons, train_test_split


def main():
    rng = np.random.default_rng(42)
    X, y = make_moons(n_samples=1000, noise=0.2, rng=rng)
    y = y.reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, rng=rng)

    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-8
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    model = Sequential(
        layers=[
            Dense(2, 16, init="he", rng=rng),
            ReLU(),
            Dense(16, 16, init="he", rng=rng),
            ReLU(),
            Dense(16, 1, init="xavier", rng=rng),
        ],
        loss=SigmoidBinaryCrossEntropy(),
        optimizer=Adam(lr=0.01),
        l2=1e-4,
    )

    history = model.fit(X_train_s, y_train, epochs=200, batch_size=32,
                         x_val=X_test_s, y_val=y_test, rng=rng)

    test_logits = model.predict(X_test_s)
    test_acc = ((test_logits > 0).astype(float) == y_test).mean()
    print(f"\nFinal test accuracy: {test_acc:.4f}")

    # --- plots ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history["loss"], label="train loss")
    axes[0].plot(history["val_loss"], label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Training curve"); axes[0].legend()

    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 300),
        np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_s = (grid - mean) / std
    probs = 1 / (1 + np.exp(-model.predict(grid_s)))
    zz = probs.reshape(xx.shape)

    axes[1].contourf(xx, yy, zz, levels=50, cmap="RdBu", alpha=0.75)
    axes[1].scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdBu", edgecolors="k", s=15)
    axes[1].set_title(f"Decision boundary (test acc={test_acc:.3f})")

    plt.tight_layout()
    out_path = "outputs/moons_result.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()

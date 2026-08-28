"""Demo 2: multi-class handwritten digit classification.

Uses sklearn.datasets.load_digits purely as a data source (1,797 8x8
grayscale images, 10 classes -- it ships locally with scikit-learn, no
download needed). This is the same spirit as MNIST at smaller scale. Every
part of the model itself -- layers, forward/backward pass, loss,
optimizer -- is this repo's own NumPy code; sklearn/matplotlib are only
used for loading data and plotting results.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

from nn import Dense, ReLU, SoftmaxCrossEntropy, Adam, Sequential
from utils import train_test_split, one_hot


def main():
    rng = np.random.default_rng(0)
    digits = load_digits()
    X, y = digits.data, digits.target  # X: (1797, 64), y: (1797,)

    X_train, X_test, y_train, y_test = train_test_split(X, y.reshape(-1, 1), test_size=0.2, rng=rng)
    y_train, y_test = y_train.ravel(), y_test.ravel()

    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-8
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    y_train_oh = one_hot(y_train, 10)
    y_test_oh = one_hot(y_test, 10)

    model = Sequential(
        layers=[
            Dense(64, 64, init="he", rng=rng),
            ReLU(),
            Dense(64, 32, init="he", rng=rng),
            ReLU(),
            Dense(32, 10, init="xavier", rng=rng),
        ],
        loss=SoftmaxCrossEntropy(),
        optimizer=Adam(lr=0.005),
        l2=1e-4,
    )

    history = model.fit(X_train_s, y_train_oh, epochs=150, batch_size=32,
                         x_val=X_test_s, y_val=y_test_oh, rng=rng)

    test_logits = model.predict(X_test_s)
    preds = test_logits.argmax(axis=1)
    test_acc = (preds == y_test).mean()
    print(f"\nFinal test accuracy: {test_acc:.4f}")

    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_test, preds):
        cm[t, p] += 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history["loss"], label="train loss")
    axes[0].plot(history["val_loss"], label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Training curve"); axes[0].legend()

    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xlabel("predicted"); axes[1].set_ylabel("actual")
    axes[1].set_title(f"Confusion matrix (test acc={test_acc:.3f})")
    axes[1].set_xticks(range(10)); axes[1].set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            axes[1].text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    out_path = "outputs/digits_result.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()

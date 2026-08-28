"""Numerical gradient checking.

The standard way to prove a from-scratch backprop implementation is
actually correct: compare the analytic gradient (from backward()) against
a finite-difference approximation of the same gradient,

    dL/dw ~= (L(w + eps) - L(w - eps)) / (2 * eps)

computed independently for every parameter. If these match to ~1e-7, the
chain-rule implementation is almost certainly right -- "the loss goes
down" is necessary but not sufficient evidence of that.
"""
import numpy as np

from nn import Dense, ReLU, SoftmaxCrossEntropy, SGD, Sequential


def relative_error(a, b):
    return np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))


def main():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 5))
    y = np.eye(3)[rng.integers(0, 3, size=4)]  # random one-hot labels

    model = Sequential(
        layers=[Dense(5, 6, rng=rng), ReLU(), Dense(6, 3, rng=rng)],
        loss=SoftmaxCrossEntropy(),
        optimizer=SGD(lr=0.0),  # lr=0: inspect grads without applying updates
    )

    # Analytic gradients via one forward + backward pass.
    logits = model.forward(x)
    model.loss.forward(logits, y)
    model.backward(model.loss.backward())

    eps = 1e-5
    max_err = 0.0
    n_checked = 0

    for layer in model.layers:
        for param, analytic_grad in layer.params_and_grads():
            it = np.nditer(param, flags=["multi_index"])
            for _ in it:
                idx = it.multi_index
                orig = param[idx]

                param[idx] = orig + eps
                loss_plus = model.loss.forward(model.forward(x), y)

                param[idx] = orig - eps
                loss_minus = model.loss.forward(model.forward(x), y)

                param[idx] = orig  # restore
                numeric_grad = (loss_plus - loss_minus) / (2 * eps)
                err = relative_error(numeric_grad, analytic_grad[idx])
                max_err = max(max_err, err)
                n_checked += 1

    print(f"Checked {n_checked} individual parameters.")
    print(f"Max relative error between analytic and numerical gradients: {max_err:.2e}")
    print("PASS (backprop matches numerical gradient)" if max_err < 1e-6
          else "FAIL (check backward() implementations)")


if __name__ == "__main__":
    main()

"""Outpatient waiting time · Synthesized with LLM-guided symbolic regression.
Synthetic operations example only. No patient data or medical advice.
Requires NumPy. Run this file to score the example and an independent test split.
"""
import numpy as np


def predict(queue, desks, service):
    return (
        5.04150989
        + 0.398179723 * service
        + 0.922513268 * queue * service / np.maximum(1, desks)
        + 0.294292815 * np.maximum(0, queue - 21)
    )


EXAMPLE = {'queue': 17, 'desks': 4, 'service': 8}


def synthetic_data(n=1184):
    rng = np.random.default_rng(419)
    queue = rng.integers(0, 41, n)
    desks = rng.integers(1, 9, n)
    service = rng.integers(3, 13, n)
    delay = 5 + 0.43 * service + 0.92 * queue * service / desks
    delay += 0.33 * np.maximum(0, queue - 22)
    target = np.maximum(0, delay + rng.normal(0, 3.2, n))
    return (queue, desks, service), target


if __name__ == "__main__":
    print("Example prediction:", round(float(predict(**EXAMPLE)), 2), "min")
    x, y = synthetic_data()
    y_test = y[1024:]
    pred = predict(*(v[1024:] for v in x))
    error = pred - y_test
    print(f"Test rows: {len(y_test)}")
    print(f"MAE: {np.mean(abs(error)):.4f} min")
    print(f"RMSE: {np.sqrt(np.mean(error ** 2)):.4f} min")
    print(f"R²: {1 - np.mean(error ** 2)/np.var(y_test):.5f}")

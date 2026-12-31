"""Detect anomalous readings in a synthetic motor temperature stream. Requires NumPy."""
import numpy as np


def predict(speed, fan, ambient):
    """Estimate expected temperature (°C) from speed, fan duty and ambient °C."""
    # Begin generated expression
    return (13.9874645
            - 7.103541549 * speed * fan
            + 0.9919059853 * ambient
            + 23.85192074 * speed ** 2
            - 2.693878306 * np.maximum(0, speed - 0.3))
    # End generated expression


THRESHOLD = 1.3912463  # Absolute residual in degrees Celsius


def data():
    """Training and validation are nominal. Test includes injected faults."""
    rng = np.random.default_rng(308)
    t = np.arange(1440 + 360 + 120)
    speed = 0.60 + 0.23 * np.sin(t / 14) + 0.12 * np.cos(t / 6)
    fan = 0.52 + 0.29 * np.cos(t / 11) + 0.11 * np.sin(t / 4)
    ambient = 22 + 2 * np.cos(t / 57) + np.sin(t / 18)
    reading = (14 + ambient + 21 * speed ** 2 - 7 * fan * speed
               + 2.3 * np.maximum(0, speed - 0.7)
               + rng.normal(0, 0.44, t.size))
    fault = np.zeros(t.size, dtype=bool)
    for start, offsets in [(14, [2.8, 4.3, 3.6]), (49, [-4.8, -3.5]),
                           (86, [0.9, 2.1, 6.5, 4.8]), (107, [-3.2])]:
        idx = 1800 + start + np.arange(len(offsets))
        fault[idx] = True
        reading[idx] += offsets
    return (speed, fan, ambient), reading, 1440, 1800, fault


def evaluate():
    inputs, target, _, start, fault = data()
    actual, truth = target[start:], fault[start:]
    predicted = predict(*(v[start:] for v in inputs))
    flagged = np.abs(actual - predicted) > THRESHOLD
    tp = np.sum(truth & flagged)
    scores = {
        "precision": float(tp / max(1, flagged.sum())),
        "recall": float(tp / max(1, truth.sum())),
        "F1": float(2 * tp / max(1, flagged.sum() + truth.sum())),
        "true_positives": int(tp),
        "false_positives": int(np.sum(~truth & flagged)),
        "false_negatives": int(np.sum(truth & ~flagged)),
    }
    return actual, predicted, scores, truth, flagged


if __name__ == "__main__":
    actual, forecast, scores, truth, flagged = evaluate()
    print("Synthetic sensor | held-out pointwise detection")
    for key, value in scores.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    print("Flagged minutes:", np.flatnonzero(flagged).tolist())

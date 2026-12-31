"""Building power demand · Synthesized with LLM-guided symbolic regression.
Synthetic building telemetry for illustration only.
Requires NumPy. Run this file to score the example and an independent test split.
"""
import numpy as np


def predict(temperature, occupancy, area):
    return (
        9.11742219
        + 0.0700590518 * occupancy
        + 0.0190306743 * area
        + 0.00170333129 * area * np.maximum(0, 12 - temperature)
        + 0.00283122613 * area * np.maximum(0, temperature - 23)
    )


EXAMPLE = {'temperature': 31, 'occupancy': 120, 'area': 1700}


def synthetic_data(n=1184):
    rng = np.random.default_rng(614)
    temperature = rng.integers(0, 41, n)
    occupancy = rng.integers(0, 261, n)
    area = 50 * rng.integers(10, 61, n)
    cooling = 0.0027 * np.maximum(0, temperature - 22)
    heating = 0.00165 * np.maximum(0, 13 - temperature)
    demand = 9 + 0.070 * occupancy + area * (0.018 + cooling + heating)
    target = np.maximum(0, demand + rng.normal(0, 3.8, n))
    return (temperature, occupancy, area), target


if __name__ == "__main__":
    print("Example prediction:", round(float(predict(**EXAMPLE)), 2), "kW")
    x, y = synthetic_data()
    y_test = y[1024:]
    pred = predict(*(v[1024:] for v in x))
    error = pred - y_test
    print(f"Test rows: {len(y_test)}")
    print(f"MAE: {np.mean(abs(error)):.4f} kW")
    print(f"RMSE: {np.sqrt(np.mean(error ** 2)):.4f} kW")
    print(f"R²: {1 - np.mean(error ** 2)/np.var(y_test):.5f}")

"""One-hour-ahead electricity demand on synthetic data. Requires NumPy."""
import numpy as np


def predict(hour, weekend, weather, yesterday):
    """Forecast MW from calendar, temperature forecast (°C), and a 24 h lag."""
    # Begin generated expression
    return (95.51134212
            - 15.02952535 * weekend
            + 2.479947826 * weather
            - 18.9956559 * np.cos(np.pi * hour / 12)
            - 5.224012046 * np.cos(np.pi * hour / 6)
            - 12.08061324 * np.sin(np.pi * hour / 12)
            - 6.084002066 * np.sin(np.pi * hour / 6)
            + 2.460081959 * np.maximum(0, 22 - weather))
    # End generated expression


def data():
    """84 training days, 14 validation days, 3 test days, plus a lag buffer."""
    rng = np.random.default_rng(412)
    t = np.arange((1 + 84 + 14 + 3) * 24)
    hour = t % 24
    weekend = ((t // 24) % 7 >= 5).astype(float)
    phase = np.pi * hour / 12
    # Forecast weather is a covariate available one hour before the target.
    weather = (21 + 6 * np.cos(phase - 4) + 4 * np.sin(t / 71)
               + 2 * np.cos(t / 31) + rng.normal(0, 0.8, t.size))
    demand = (150 - 19 * np.cos(phase) - 12 * np.sin(phase)
              + 8 * np.cos(2 * phase + 2.3) - 15 * weekend
              + 2.5 * np.maximum(0, weather - 22)
              + rng.normal(0, 2.6, t.size))
    inputs = hour[24:], weekend[24:], weather[24:], demand[:-24]
    return inputs, demand[24:], 84 * 24, 98 * 24


def evaluate():
    inputs, target, _, start = data()
    actual = target[start:]
    predicted = predict(*(v[start:] for v in inputs))
    delta = predicted - actual
    metrics = {
        "MAE": float(np.mean(np.abs(delta))),
        "RMSE": float(np.sqrt(np.mean(delta ** 2))),
        "MAPE": float(100 * np.mean(np.abs(delta / actual))),
        "lag24_MAE": float(np.mean(np.abs(inputs[-1][start:] - actual))),
    }
    return actual, predicted, metrics


if __name__ == "__main__":
    actual, forecast, scores = evaluate()
    print("Synthetic electricity demand | held-out rolling one-hour forecasts")
    for key, value in scores.items():
        print(f"{key}: {value:.4f} " + ("%" if key == "MAPE" else "MW"))
    print(f"{len(actual)} hourly observations")

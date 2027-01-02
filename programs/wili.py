"""Web reconstruction of a WiLI-2018 feature weight in Appendix D.
Only weight v is shown. The complete classifier is not included.
"""
from math import log1p


def predict(n, tf, prop, other):
    """n counts documents, tf counts occurrences and other equals share - n."""
    if not (1 <= n <= tf):
        raise ValueError("Expected 1 <= n <= tf")
    stable = (n / (n + 1.3)) ** 0.55 * (n / tf) ** 0.25
    v = stable * log1p(prop / (0.35 + 0.007 * other))
    return v


if __name__ == "__main__":
    print(predict(n=10, tf=30, prop=0.6, other=20))

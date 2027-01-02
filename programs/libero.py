"""Web reconstruction of one LIBERO-PRO term in Appendix C.2.
Only the joint correction is shown. The complete controller is not included.
"""
from math import tanh


def predict(g, v):
    """Return the adjustment in radians before applying joint limits."""
    g = max(-4.0, min(4.0, g))
    v = max(-4.0, min(4.0, v))
    f = -0.00495 + 1.07148 * tanh(g - v) + 0.01425 * g * abs(g)
    return 0.25 * max(-0.010, min(0.010, 0.008 * f))


if __name__ == "__main__":
    print(predict(g=1.5, v=0.5), "rad")

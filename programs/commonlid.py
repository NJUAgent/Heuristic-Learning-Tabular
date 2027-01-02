"""Web reconstruction of a CommonLID score correction in Appendix D.
Only the correction is shown. The complete classifier is not included.
"""
from math import tanh


def predict(I, u):
    """I measures character matches. u is the log ratio for a length bin."""
    score = (0.773724 - I) / (0.1 + abs(u))
    return 0.012 * tanh(score)


if __name__ == "__main__":
    print(predict(I=0.65, u=0.25))

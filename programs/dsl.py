"""Web reconstruction of a DSL 2015 Test A score term in Appendix D.
Only the interaction is shown. The complete classifier is not included.
"""


def predict(C, B):
    """C combines token and bigram matches. B scores bigrams alone."""
    return 1.654265 * (C * (C + B))


if __name__ == "__main__":
    print(predict(C=0.75, B=0.25))

from math import log2


def metrics(ids, labels):
    def dcg(grades):
        return sum((2**g - 1) / log2(i + 2) for i, g in enumerate(grades[:10]))

    relevant = sum(g > 0 for g in labels.values())
    if not relevant:
        return None
    grades = [labels[a] for a in ids[:10]]
    return {
        "ndcg10": dcg(grades) / dcg(sorted(labels.values(), reverse=True)),
        "pooled_recall10": sum(g > 0 for g in grades) / relevant,
        "mrr10": next((1 / i for i, g in enumerate(grades, 1) if g > 0), 0),
    }

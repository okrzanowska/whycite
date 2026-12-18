"""Metrics for the attribution benchmark. Standard library only.

Two questions are measured:

- **Which source?** For supported sentences: is the true source ranked first (top-1
  accuracy)?
- **Is it supported at all?** For every sentence: does a low support score flag the
  fabricated and outside sentences? Reported as AUROC, which needs no threshold, and as
  precision and recall of ``unsupported()`` at a given threshold.
"""

from __future__ import annotations

from collections.abc import Sequence


def auroc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Probability that a random positive scores higher than a random negative.

    This is the area under the ROC curve, computed as the Mann-Whitney U statistic:
    0.5 means the score cannot tell the groups apart, 1.0 means it always can. Ties
    count as half.

    >>> auroc([0.9, 0.8], [0.1, 0.2])
    1.0
    >>> auroc([0.5], [0.5])
    0.5
    """
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def precision_recall(
    support: Sequence[float], unsupported: Sequence[bool], threshold: float
) -> tuple[float, float]:
    """Precision and recall of flagging sentences whose support is below `threshold`.

    Args:
        support: The best source score of every sentence (`AttributionResult.support`).
        unsupported: True for sentences that no source states (the ground truth).
        threshold: Sentences with support below it are flagged, as in ``unsupported()``.

    >>> precision_recall([0.9, 0.1, 0.2], [False, True, True], threshold=0.5)
    (1.0, 1.0)
    >>> precision_recall([0.9, 0.1, 0.2], [False, True, False], threshold=0.5)
    (0.5, 1.0)
    """
    flagged = [s < threshold for s in support]
    true_positives = sum(f and u for f, u in zip(flagged, unsupported, strict=True))
    precision = true_positives / sum(flagged) if any(flagged) else float("nan")
    recall = true_positives / sum(unsupported) if any(unsupported) else float("nan")
    return precision, recall


def best_threshold(support: Sequence[float], unsupported: Sequence[bool]) -> float:
    """The threshold with the highest F1 score for flagging unsupported sentences.

    It is chosen on the same data it is evaluated on, so the precision and recall at
    this threshold are optimistic: read them as "the best this score could do".

    >>> best_threshold([0.9, 0.8, 0.1, 0.2], [False, False, True, True])
    0.8
    """
    best, best_f1 = float("nan"), -1.0
    for threshold in sorted(set(support)):
        precision, recall = precision_recall(support, unsupported, threshold)
        if precision != precision or recall != recall or precision + recall == 0:  # nan or zero
            continue
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best, best_f1 = threshold, f1
    return best


def top1_accuracy(rows: Sequence[Sequence[float]], true_sources: Sequence[int]) -> float:
    """Share of sentences whose highest-scoring source is the true one.

    Ties are broken by source order, like `AttributionResult.top_sources`.

    >>> top1_accuracy([[0.1, 0.9], [0.8, 0.2]], [1, 1])
    0.5
    """
    if not rows:
        return float("nan")
    hits = sum(
        max(range(len(row)), key=lambda j: (row[j], -j)) == true
        for row, true in zip(rows, true_sources, strict=True)
    )
    return hits / len(rows)

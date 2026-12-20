"""Explicit opt-in thresholds tied to an index and retrieval configuration."""

import json
import math
import os
from pathlib import Path


def threshold(method, cleaner, revision):
    path = os.getenv("SHOPSENSE_CALIBRATION")
    if not path:
        return None
    try:
        report = json.loads(Path(path).read_text(encoding="utf8"))
        config = report["methods"][method]
        cut = float(config["threshold"])
        if (
            report["revision"] != revision
            or report["cleaner"] != cleaner
            or not math.isfinite(cut)
            or not config["positive_count"]
            or not config["negative_count"]
        ):
            raise ValueError
        return cut
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("Missing or incompatible abstention calibration") from exc


def fit(positive, negative):
    if not positive or not negative:
        raise ValueError("Both classes required")
    scores = sorted(set(positive + negative))

    def balanced_accuracy(t):
        return (
            sum(x >= t for x in positive) / len(positive)
            + sum(x < t for x in negative) / len(negative)
        ) / 2

    candidates = scores + [math.nextafter(scores[-1], float("inf"))]
    cut = max(candidates, key=balanced_accuracy)
    return dict(
        threshold=cut,
        positive_count=len(positive),
        negative_count=len(negative),
        training_balanced_accuracy=balanced_accuracy(cut),
    )

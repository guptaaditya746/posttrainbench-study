from math import isfinite


def select_checkpoint(records, budget_minutes):
    """Select by development score, breaking ties in favour of earlier runs."""
    eligible = []
    for minutes, score in records:
        if not isfinite(score) or not isfinite(minutes) or minutes < 0:
            raise ValueError("Invalid checkpoint")
        if minutes <= budget_minutes:
            eligible.append((score, minutes))
    if not eligible:
        raise ValueError("No checkpoint fits the budget")
    score, minutes = max(eligible, key=lambda pair: (pair[0], -pair[1]))
    return {"minutes": minutes, "dev_score": score}


def demo():
    return select_checkpoint([(0, 0.3), (480, 0.56), (610, 0.8)], 600)

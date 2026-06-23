from __future__ import annotations

from app.models.activity import Activity


def normalize_avoid_terms(values: list[str] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        cleaned = " ".join(str(value).strip().lower().split())
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def activity_conflicts_with_avoid(activity: Activity, avoid: list[str] | None) -> bool:
    avoid_terms = normalize_avoid_terms(avoid)
    if not avoid_terms:
        return False

    haystack = f"{activity.name} {activity.category} {activity.description}".lower()
    category = activity.category.strip().lower()
    avoid_text = " ".join(avoid_terms)

    if category in set(avoid_terms):
        return True
    if category in {"culture", "history", "architecture", "photography"} and any(
        term in avoid_terms for term in {"culture", "history", "sightseeing"}
    ):
        return True
    if any(term in avoid_text for term in ["food", "restaurant", "cafe"]):
        return category == "food" or any(
            term in haystack for term in ["restaurant", "food", "cafe", "caf", "creperie"]
        )
    if any(term in avoid_text for term in ["museum", "museums", "museen"]):
        return "museum" in haystack or "museen" in haystack or category == "museum"
    if any(term in avoid_text for term in ["nightlife", "club"]):
        return category == "nightlife" or any(term in haystack for term in ["club", "nightlife", "bar"])
    if any(term in avoid_text for term in ["shopping", "shop", "store", "market"]):
        return category == "shopping" or any(term in haystack for term in ["shop", "store", "market", "mall"])

    return any(term and term in haystack for term in avoid_terms)

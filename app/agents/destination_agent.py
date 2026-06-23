from __future__ import annotations

from app.models.travel_request import TravelRequest
from app.tools.openai_runtime import call_function_json, demo_fallback_enabled


DESTINATION_FUNCTION_SCHEMA = {
    "type": "object",
    "properties": {
        "destination": {"type": "string"},
        "summary": {"type": "string"},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "score": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["city", "score", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["destination", "summary", "candidates"],
    "additionalProperties": False,
}


def resolve_destination(request: TravelRequest) -> dict:
    """Resolve country/open requests into a concrete city before tool calls."""
    destination = request.destination.strip()
    if not request.needs_destination_recommendation and request.destination_scope == "city":
        return {
            "destination": destination,
            "changed": False,
            "summary": "Destination was already a concrete city.",
            "candidates": [],
        }

    if demo_fallback_enabled():
        return _fallback_destination(request)

    try:
        data = call_function_json(
            system_prompt=(
                "You are a Destination Decision Agent for a travel planner. "
                "If the user gave a country/region or asked which city is best, choose one concrete city. "
                "Optimize for interests, avoid list, travel style, realistic availability of activities, "
                "and any optional destination description the user provided. "
                "Return strict JSON with keys: destination, summary, candidates. "
                "candidates is a list of objects with city, score, reason. "
                "Never choose a fallback city from old memory when the request explicitly names a country."
            ),
            payload={
                "destination": request.destination,
                "destination_scope": request.destination_scope,
                "needs_destination_recommendation": request.needs_destination_recommendation,
                "destination_reasoning": request.destination_reasoning,
                "interests": request.interests,
                "avoid": request.avoid,
                "duration_days": request.duration_days,
                "budget": {"amount": request.budget, "currency": "EUR"},
                "travel_style": request.travel_style,
            },
            model_env="OPENAI_DESTINATION_MODEL",
            function_name="decide_destination",
            function_description="Choose a concrete destination city for planning.",
            parameters=DESTINATION_FUNCTION_SCHEMA,
        )
    except Exception:
        return _fallback_destination(request)

    selected = str(data.get("destination") or "").strip()
    if not selected:
        return _fallback_destination(request)

    return {
        "destination": selected,
        "changed": selected.lower() != destination.lower(),
        "summary": str(data.get("summary") or "").strip()
        or f"Selected {selected} as the concrete planning city.",
        "candidates": data.get("candidates") if isinstance(data.get("candidates"), list) else [],
    }


def _fallback_destination(request: TravelRequest) -> dict:
    destination = request.destination.strip()
    if request.needs_destination_recommendation or request.destination_scope in {"country", "region", "open"}:
        return {
            "destination": destination,
            "changed": False,
            "summary": (
                "Destination recommendation could not be resolved because the AI decision step failed "
                "or demo mode is active. The app kept the explicit destination or description instead of "
                "using a hardcoded city fallback."
            ),
            "candidates": [],
            "unresolved": True,
        }
    return {
        "destination": destination,
        "changed": False,
        "summary": "Kept the requested destination because no stronger recommendation rule matched.",
        "candidates": [],
    }

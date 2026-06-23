from __future__ import annotations

import json

from app.models.itinerary import Itinerary, ValidationResult
from app.models.user_profile import UserProfile
from app.services.budget_strategy import budget_utilization, target_budget_range
from app.tools.openai_runtime import ai_provider, run_function_calling_agent


def run_agentic_quality_review(
    itinerary: Itinerary,
    budget: float,
    profile: UserProfile,
    validation: ValidationResult,
) -> dict:
    """Run an OpenAI Agents SDK quality review with function tools."""
    if ai_provider() != "openai":
        return {
            "enabled": False,
            "summary": "Agents SDK quality review skipped because AI_PROVIDER is not openai.",
        }

    tools = [
        {
            "name": "assess_budget_quality",
            "description": "Assess whether the itinerary uses the available budget meaningfully.",
            "parameters": {
                "type": "object",
                "properties": {
                    "available_budget": {"type": "number"},
                    "planned_cost": {"type": "number"},
                    "travel_style": {"type": "string"},
                    "budget_preference": {"type": "string"},
                },
                "required": ["available_budget", "planned_cost", "travel_style", "budget_preference"],
                "additionalProperties": False,
            },
            "execute": lambda args: json.dumps(
                _budget_assessment(
                    available_budget=float(args.get("available_budget") or 0),
                    planned_cost=float(args.get("planned_cost") or 0),
                    travel_style=str(args.get("travel_style") or "balanced"),
                    budget_preference=str(args.get("budget_preference") or "medium"),
                ),
                ensure_ascii=True,
            ),
        },
        {
            "name": "assess_validation_quality",
            "description": "Assess whether deterministic validation left unresolved issues.",
            "parameters": {
                "type": "object",
                "properties": {
                    "error_count": {"type": "integer"},
                    "warning_count": {"type": "integer"},
                },
                "required": ["error_count", "warning_count"],
                "additionalProperties": False,
            },
            "execute": lambda args: json.dumps(
                _validation_assessment(
                    error_count=int(args.get("error_count") or 0),
                    warning_count=int(args.get("warning_count") or 0),
                ),
                ensure_ascii=True,
            ),
        },
        {
            "name": "submit_quality_review",
            "description": "Submit the final travel quality review JSON.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "budget_assessment": {"type": "string"},
                    "validation_assessment": {"type": "string"},
                    "improvements": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["summary", "budget_assessment", "validation_assessment", "improvements"],
                "additionalProperties": False,
            },
            "execute": lambda args: args,
        },
    ]

    prompt_payload = {
        "destination": itinerary.destination,
        "budget": budget,
        "planned_cost": itinerary.total_cost,
        "budget_utilization": round(budget_utilization(itinerary, budget), 3),
        "profile": profile.to_dict(),
        "validation": {
            "ok": validation.ok,
            "error_count": validation.error_count,
            "warning_count": validation.warning_count,
            "issues": [
                {
                    "severity": issue.severity,
                    "type": issue.issue_type,
                    "message": issue.message,
                }
                for issue in validation.issues
            ],
        },
    }

    try:
        result = run_function_calling_agent(
            system_prompt=(
                "You are a quality review agent for a personalized travel planner. "
                "Use the provided tools to assess budget quality and validation quality. "
                "Return only strict JSON with keys: summary, budget_assessment, validation_assessment, improvements. "
                "improvements must be a short list. Be concrete and concise."
            ),
            payload=prompt_payload,
            model_env="OPENAI_QUALITY_REVIEW_MODEL",
            tools=tools,
            terminal_tool_names={"submit_quality_review"},
        )
        result["enabled"] = True
        result.setdefault("improvements", [])
        return result
    except Exception as exc:
        return {
            "enabled": False,
            "summary": f"OpenAI function-calling quality review failed: {exc}",
        }


def _parse_review(text: str) -> dict:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {
            "enabled": True,
            "summary": text,
            "budget_assessment": "",
            "validation_assessment": "",
            "improvements": [],
        }
    if not isinstance(data, dict):
        return {"enabled": True, "summary": text}
    data["enabled"] = True
    data.setdefault("improvements", [])
    return data


def _budget_assessment(available_budget: float, planned_cost: float, travel_style: str, budget_preference: str) -> dict:
    target_min, target_max = target_budget_range(
        available_budget,
        UserProfile(travel_style=travel_style, budget_preference=budget_preference),
    )
    utilization = planned_cost / available_budget if available_budget else 0
    if planned_cost < target_min:
        status = "underused"
    elif planned_cost > target_max:
        status = "high_but_allowed"
    else:
        status = "good"
    return {
        "status": status,
        "utilization": round(utilization, 3),
        "target_min": round(target_min, 2),
        "target_max": round(target_max, 2),
    }


def _validation_assessment(error_count: int, warning_count: int) -> dict:
    if error_count:
        status = "blocking_errors"
    elif warning_count:
        status = "warnings_remaining"
    else:
        status = "clean"
    return {"status": status, "errors": error_count, "warnings": warning_count}

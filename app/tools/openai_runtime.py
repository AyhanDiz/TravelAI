from __future__ import annotations

import json
import os
from pathlib import Path
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=True)

_OPENAI_USAGE_RECORDS: list[dict] = []


class MissingOpenAIKeyError(RuntimeError):
    pass


class MissingLocalAIError(RuntimeError):
    pass


def ai_provider() -> str:
    return "openai"


def demo_fallback_enabled() -> bool:
    return False


def fast_planning_enabled() -> bool:
    return os.getenv("TRAVEL_FAST_PLANNING", "false").lower() == "true"


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise MissingOpenAIKeyError(
            "OPENAI_API_KEY is required."
        )
    return OpenAI()


def openai_model(env_name: str, default: str = "gpt-5-nano") -> str:
    return os.getenv(env_name, default)


def reset_openai_usage_records() -> None:
    _OPENAI_USAGE_RECORDS.clear()


def openai_usage_records() -> list[dict]:
    return list(_OPENAI_USAGE_RECORDS)


def generate_json(system_prompt: str, payload: dict, model_env: str) -> dict:
    return _generate_openai_json(system_prompt, payload, model_env)


def call_function_json(
    system_prompt: str,
    payload: dict,
    model_env: str,
    function_name: str,
    function_description: str,
    parameters: dict,
) -> dict:
    """Use OpenAI function calling to return a single structured JSON object."""
    client = get_openai_client()
    model = openai_model(model_env)
    messages = [
        {
            "role": "system",
            "content": (
                f"{system_prompt}\n\n"
                "You must respond by calling the provided function exactly once. "
                "Do not include markdown, explanations, or extra text."
            ),
        },
        {
            "role": "user",
            "content": f"Input JSON:\n{json.dumps(payload, ensure_ascii=True)}",
        },
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": function_name,
                    "description": function_description,
                    "parameters": parameters,
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": function_name}},
    )
    _record_openai_usage(model_env, model, response)
    message = response.choices[0].message
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        arguments = tool_calls[0].function.arguments or "{}"
        return _loads_json_object(arguments)
    return _loads_json_object(message.content or "{}")


def run_function_calling_agent(
    system_prompt: str,
    payload: dict,
    model_env: str,
    tools: list[dict],
    max_turns: int = 6,
    tool_call_log: list[dict] | None = None,
    terminal_tool_names: set[str] | None = None,
) -> dict:
    """Run a small OpenAI function-calling loop and return the final JSON object."""
    client = get_openai_client()
    model = openai_model(model_env)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"{system_prompt}\n\n"
                "Use the available functions as needed. "
                "Return only strict JSON in the final response."
            ),
        },
        {
            "role": "user",
            "content": f"Input JSON:\n{json.dumps(payload, ensure_ascii=True)}",
        },
    ]
    tool_map = {tool["name"]: tool["execute"] for tool in tools}
    tool_specs = [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in tools
    ]

    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tool_specs,
            tool_choice="auto",
        )
        _record_openai_usage(model_env, model, response)
        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        if tool_calls:
            terminal_result: dict | None = None
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": tool_call.type,
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                        for tool_call in tool_calls
                    ],
                }
            )
            for tool_call in tool_calls:
                executor = tool_map.get(tool_call.function.name)
                if tool_call_log is not None:
                    try:
                        arguments = json.loads(tool_call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    tool_call_log.append(
                        {
                            "tool": tool_call.function.name,
                            "arguments": arguments,
                        }
                    )
                if terminal_tool_names and tool_call.function.name in terminal_tool_names:
                    arguments = tool_call.function.arguments or "{}"
                    terminal_result = _loads_json_object(arguments)
                if executor is None:
                    tool_result = {"error": f"Unknown tool: {tool_call.function.name}"}
                else:
                    try:
                        arguments = json.loads(tool_call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    tool_result = executor(arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result, ensure_ascii=True),
                    }
                )
            if terminal_result is not None:
                return terminal_result
            continue
        return _loads_json_object(message.content or "{}")

    raise MissingLocalAIError("Function-calling agent did not finish within the allowed turns.")


def _generate_openai_json(system_prompt: str, payload: dict, model_env: str) -> dict:
    client = get_openai_client()
    model = openai_model(model_env)
    messages = [
        {
            "role": "system",
            "content": (
                f"{system_prompt}\n\n"
                "Return only one valid JSON object. "
                "Do not include markdown, code fences, explanations, or extra text."
            ),
        },
        {
            "role": "user",
            "content": (
                "Input JSON:\n"
                f"{json.dumps(payload, ensure_ascii=True)}"
            ),
        },
    ]

    if hasattr(client, "responses"):
        response = client.responses.create(model=model, input=messages)
        _record_openai_usage(model_env, model, response)
        return _loads_json_object(response.output_text)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
    )
    _record_openai_usage(model_env, model, response)
    return _loads_json_object(response.choices[0].message.content or "{}")


def _loads_json_object(text: str) -> dict:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        object_text = _extract_first_json_object(text)
        if not object_text:
            raise
        try:
            data = json.loads(object_text)
        except json.JSONDecodeError:
            data = json.loads(object_text, strict=False)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the AI provider.")
    return data


def _extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _record_openai_usage(name: str, model: str, response) -> None:
    usage = getattr(response, "usage", None)
    input_tokens = _usage_value(usage, "input_tokens", "prompt_tokens")
    output_tokens = _usage_value(usage, "output_tokens", "completion_tokens")
    _OPENAI_USAGE_RECORDS.append(
        {
            "name": name.lower(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
    )


def _usage_value(usage, *names: str) -> int:
    if usage is None:
        return 0
    for name in names:
        if isinstance(usage, dict):
            value = usage.get(name)
        else:
            value = getattr(usage, name, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0
    return 0

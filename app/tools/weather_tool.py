from __future__ import annotations

import os
from functools import lru_cache

import requests

from app.services.destination_normalizer import normalize_destination


BASE_URL = "https://api.weatherapi.com/v1/forecast.json"
RAIN_THRESHOLD = 60


def get_weather(destination: str, days: int = 3) -> dict:
    """Return an agent-friendly forecast summary for validation and optimization."""
    weather_result = get_weather_forecast(destination, days=days)
    forecast = weather_result["forecast"]
    rainy_days = [day for day in forecast if day["is_rainy"]]
    summary = _build_summary(forecast)
    if weather_result.get("warning"):
        summary = f"{summary} {weather_result['warning']}"
    return {
        "provider": weather_result["provider"],
        "summary": summary,
        "rain_expected": bool(rainy_days),
        "max_rain_chance": max((day["rain_chance"] for day in forecast), default=0),
        "temperature_c": forecast[0]["avg_temp_c"] if forecast else None,
        "forecast": forecast,
        **({"warning": weather_result["warning"]} if weather_result.get("warning") else {}),
    }


def build_fallback_weather(destination: str, days: int = 3, warning: str | None = None) -> dict:
    city = normalize_destination(destination)
    forecast = _fallback_forecast(city, max(1, min(int(days), 14)))
    summary = _build_summary(forecast)
    if warning:
        summary = f"{summary} {warning}"
    payload = {
        "provider": "fallback" if not warning else "weatherapi_fallback",
        "summary": summary,
        "rain_expected": bool(any(day["is_rainy"] for day in forecast)),
        "max_rain_chance": max((day["rain_chance"] for day in forecast), default=0),
        "temperature_c": forecast[0]["avg_temp_c"] if forecast else None,
        "forecast": forecast,
    }
    if warning:
        payload["warning"] = warning
    return payload


@lru_cache(maxsize=128)
def get_weather_forecast(city: str, days: int = 3) -> dict:
    api_key = _weather_api_key()
    days = max(1, min(int(days), 14))
    city = normalize_destination(city)
    if not api_key:
        return {"provider": "fallback", "forecast": _fallback_forecast(city, days)}

    try:
        response = requests.get(
            BASE_URL,
            params={
                "key": api_key,
                "q": city,
                "days": days,
                "aqi": "no",
                "alerts": "no",
                "lang": "de",
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()

        forecast: list[dict] = []
        for day in data["forecast"]["forecastday"]:
            rain_chance = int(day["day"].get("daily_chance_of_rain") or 0)
            forecast.append(
                {
                    "date": day["date"],
                    "city": data["location"]["name"],
                    "country": data["location"]["country"],
                    "condition": day["day"]["condition"]["text"],
                    "avg_temp_c": round(day["day"]["avgtemp_c"], 1),
                    "max_temp_c": round(day["day"]["maxtemp_c"], 1),
                    "rain_chance": rain_chance,
                    "humidity": day["day"]["avghumidity"],
                    "is_rainy": rain_chance >= RAIN_THRESHOLD,
                }
            )
        if not forecast:
            raise ValueError("WeatherAPI returned no forecast days.")
        return {
            "provider": "weatherapi",
            "forecast": forecast,
        }
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        warning = f"Weatherdaten konnten nicht geladen werden, daher wird ein Fallback genutzt. ({exc})"
        return {
            "provider": "weatherapi_fallback",
            "warning": warning,
            "forecast": _fallback_forecast(city, days),
        }


def _weather_api_key() -> str | None:
    return os.getenv("WEATHER_API_KEY") or os.getenv("Weather_API_KEY")


def _build_summary(forecast: list[dict]) -> str:
    if not forecast:
        return "No forecast available."
    first = forecast[0]
    return (
        f"{first['city']}: {first['condition']}, "
        f"{first['avg_temp_c']} C avg, max rain chance "
        f"{max(day['rain_chance'] for day in forecast)}%."
    )


def _fallback_forecast(city: str, days: int) -> list[dict]:
    return [
        {
            "date": f"day_{day_number}",
            "city": city,
            "country": "unknown",
            "condition": "Fallback weather",
            "avg_temp_c": 22.0,
            "max_temp_c": 25.0,
            "rain_chance": 10,
            "humidity": 55,
            "is_rainy": False,
        }
        for day_number in range(1, days + 1)
    ]

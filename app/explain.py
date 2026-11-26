"""Turns SHAP values into a short, honest sentence."""

from __future__ import annotations

from src.aqi import features as F

ADVICE = {
    "Good": "Air quality is good.",
    "Satisfactory": "Acceptable for most people; unusually sensitive people may notice effects.",
    "Moderate": "People with lung or heart disease, children and older adults should reduce prolonged heavy exertion outdoors.",
    "Poor": "Most people may feel discomfort with prolonged exposure; sensitive groups should limit time outdoors.",
    "Very Poor": "Respiratory illness is likely with prolonged exposure; avoid heavy outdoor activity.",
    "Severe": "Health effects are serious even for healthy people; stay indoors where possible.",
}


def group(shap_values: dict[str, float]) -> list[dict]:
    """Adds up features that read as one thing to a person (the four time-of-year features) and sorts by size."""
    totals: dict[str, float] = {}
    for name, value in shap_values.items():
        label = F.READABLE.get(name, name)
        totals[label] = totals.get(label, 0.0) + value
    return sorted(({"label": k, "effect": round(v, 1)} for k, v in totals.items()), key=lambda r: -abs(r["effect"]))


def sentence(contributions: list[dict], today: float, forecast: float, target: str, days_ahead: int = 1) -> str:
    when = "Tomorrow's" if days_ahead == 1 else f"The AQI {days_ahead} days from now is"
    change = forecast - today
    direction = "about the same as" if abs(change) < 5 else ("higher than" if change > 0 else "lower than")
    noun = "AQI is forecast at" if days_ahead == 1 else "forecast at"
    head = f"{when} {noun} {forecast:.0f}, {direction} today's {today:.0f}."
    if target != "delta":
        head = f"{when} {noun} {forecast:.0f} (today: {today:.0f})."
    pushing = [c for c in contributions if abs(c["effect"]) >= 3]
    if not pushing:
        return head + " No single input moves the forecast much."
    up = [c for c in pushing if c["effect"] > 0][:2]
    down = [c for c in pushing if c["effect"] < 0][:2]
    parts = []
    if up:
        parts.append("pushing it up: " + " and ".join(f"{c['label']} (+{c['effect']:.0f})" for c in up))
    if down:
        parts.append("pulling it down: " + " and ".join(f"{c['label']} ({c['effect']:.0f})" for c in down))
    suffix = " relative to today's AQI" if target == "delta" else " relative to the average AQI"
    return f"{head} The biggest effects{suffix} are " + "; ".join(parts) + "."

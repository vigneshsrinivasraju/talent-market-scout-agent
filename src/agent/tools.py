"""LangChain tools for fetching real job postings from Adzuna."""

import math
import re
import time
from typing import Any

import requests
from langchain_core.tools import tool

from .config import load_settings
from .salary import COUNTRY_CURRENCIES


API_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
REQUEST_TIMEOUT_SECONDS = 10
MAX_429_RETRIES = 3


@tool
def search_adzuna_jobs(
    title: str,
    location: str,
    country: str,
    page: int = 1,
    results_per_page: int = 20,
    max_days_old: int = 30,
) -> dict[str, Any]:
    """Search Adzuna listings and return normalized job records.

    Adzuna returns a description snippet rather than a full job description.
    API or network failures are returned as an error object so the agent can recover.
    """
    if not isinstance(country, str) or not isinstance(title, str) or not isinstance(location, str):
        return _error("Title, location, and country must be text values.")
    country_code = country.strip().lower()
    if not re.fullmatch(r"[a-z]{2}", country_code):
        return _error("Country must be a two-letter code, such as 'in' or 'us'.")
    if not title.strip() or not location.strip():
        return _error("Both title and location are required for an Adzuna search.")
    numeric_values = (page, results_per_page, max_days_old)
    if any(not isinstance(value, int) or isinstance(value, bool) for value in numeric_values):
        return _error("Page, results_per_page, and max_days_old must be whole numbers.")
    if page < 1 or results_per_page < 1 or max_days_old < 1:
        return _error("Page, results_per_page, and max_days_old must be positive numbers.")

    try:
        settings = load_settings()
    except RuntimeError as exc:
        return _error(str(exc))

    url = f"{API_BASE_URL}/{country_code}/search/{page}"
    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": title.strip(),
        "where": location.strip(),
        "results_per_page": results_per_page,
        "max_days_old": max_days_old,
    }

    response = None
    for attempt in range(MAX_429_RETRIES + 1):
        try:
            response = requests.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.Timeout:
            return _error("The Adzuna request timed out after 10 seconds.")
        except requests.RequestException as exc:
            # Report the exception type only; request details can contain credential-bearing URLs.
            return _error(f"The Adzuna request failed ({type(exc).__name__}).")

        if response.status_code != 429:
            break
        if attempt == MAX_429_RETRIES:
            return _error("Adzuna rate-limited the request after three retries (HTTP 429).")

        # Wait 1, 2, then 4 seconds before retrying a rate-limited request.
        time.sleep(2**attempt)

    if response is None:
        return _error("The Adzuna request did not return a response.")
    if not 200 <= response.status_code < 300:
        return _error(f"Adzuna returned HTTP {response.status_code}.")

    try:
        payload = response.json()
    except ValueError:
        return _error("Adzuna returned a response that was not valid JSON.")
    if not isinstance(payload, dict):
        return _error("Adzuna returned an unexpected response format.")
    if "error" in payload:
        return _error("Adzuna reported an API error.")

    results = payload.get("results")
    if not isinstance(results, list):
        return _error("Adzuna's response did not include a job results list.")

    jobs = [
        _normalize_job(item, country_code)
        for item in results
        if isinstance(item, dict)
    ]
    return {
        "ok": True,
        "jobs": jobs,
        "total_count": _safe_count(payload.get("count"), len(jobs)),
        "page": page,
    }


def _normalize_job(item: dict[str, Any], country_code: str = "") -> dict[str, Any]:
    """Map Adzuna's nested response fields into the agent's stable posting shape."""
    company = item.get("company")
    if isinstance(company, dict):
        company = company.get("display_name")

    location = item.get("location")
    if isinstance(location, dict):
        location_text = location.get("display_name")
        if not location_text:
            area = location.get("area", [])
            location_text = ", ".join(str(part) for part in area) if isinstance(area, list) else ""
    else:
        location_text = location

    return {
        "id": _optional_text(item.get("id")),
        "title": _optional_text(item.get("title")) or "",
        "company": _optional_text(company),
        "location": _optional_text(location_text),
        "salary_min": _safe_number(item.get("salary_min")),
        "salary_max": _safe_number(item.get("salary_max")),
        # The country market supplies a currency even if the posting has no currency field.
        "salary_currency": _optional_text(item.get("salary_currency"))
        or COUNTRY_CURRENCIES.get(country_code.lower()),
        # Keep a period when supplied; the salary module records its annual assumption if absent.
        "salary_period": _optional_text(
            item.get("salary_period") or item.get("salary_frequency") or item.get("period")
        ),
        "country_code": country_code.lower() or None,
        "description": _optional_text(item.get("description")) or "",
        "created": _optional_text(item.get("created")),
        "url": _optional_text(item.get("redirect_url") or item.get("url")),
    }


def _optional_text(value: Any) -> str | None:
    """Convert a present API value to trimmed text, keeping missing values as None."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _safe_number(value: Any) -> float | None:
    """Convert numeric salary values without allowing malformed or infinite numbers."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_count(value: Any, fallback: int) -> int:
    """Use Adzuna's total result count when valid, otherwise the page result count."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _error(message: str) -> dict[str, Any]:
    """Keep tool failures machine-readable and avoid leaking request credentials."""
    return {"ok": False, "jobs": [], "error": message}

"""Deterministic salary cleaning, annualization, currency conversion, and summaries."""

import math
import re
from statistics import median
from typing import Any

import requests


FX_RATES_URL = "https://api.frankfurter.dev/v2/rates"
FX_TIMEOUT_SECONDS = 6

# These are the Adzuna country markets supported by the search plan and their local currencies.
COUNTRY_CURRENCIES = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

# A full-time year is 52 weeks of 40 hours; these are explicit, explainable assumptions.
ANNUALIZATION_FACTORS = {
    "annual": 1,
    "year": 1,
    "yearly": 1,
    "hour": 2080,
    "hourly": 2080,
    "hr": 2080,
    "month": 12,
    "monthly": 12,
    "week": 52,
    "weekly": 52,
    "fortnight": 26,
    "fortnightly": 26,
    "biweekly": 26,
    "day": 260,
    "daily": 260,
}


def analyze_salaries(
    postings: list[dict[str, Any]], target_currency: str | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Compute an annual pay summary and separate user-facing notes without using an LLM."""
    notes: list[str] = []
    currency = (target_currency or "INR").strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", currency):
        notes.append(f"Currency '{currency}' was invalid; salary values use INR instead.")
        currency = "INR"

    salary_rows: list[dict[str, Any]] = []
    disclosed_count = 0
    invalid_count = 0
    invalid_period_count = 0
    missing_currency_count = 0
    missing_period_assumed = False

    for posting in postings:
        if not isinstance(posting, dict):
            continue
        low = _positive_number(posting.get("salary_min"))
        high = _positive_number(posting.get("salary_max"))
        if low is None and high is None:
            continue
        disclosed_count += 1

        if low is None:
            low = high
        if high is None:
            high = low
        if low is None or high is None or low > high:
            invalid_count += 1
            continue

        source_currency = _posting_currency(posting)
        if not source_currency:
            missing_currency_count += 1
            continue

        period_value = posting.get("salary_period") or posting.get("salary_frequency")
        period = _normalize_period(period_value, posting.get("description", ""))
        if period is None:
            if period_value:
                invalid_period_count += 1
                continue
            # Adzuna's salary_min and salary_max are treated as annual when no period is supplied.
            period = "annual"
            missing_period_assumed = True
        multiplier = ANNUALIZATION_FACTORS[period]

        salary_rows.append(
            {
                "currency": source_currency,
                "midpoint": ((low + high) / 2) * multiplier,
            }
        )

    exchange_rates, rate_date, rate_error = _fetch_conversion_rates(
        {row["currency"] for row in salary_rows}, currency
    )
    if rate_error:
        notes.append(rate_error)

    converted: list[float] = []
    missing_rate_count = 0
    for row in salary_rows:
        source_currency = row["currency"]
        rate = exchange_rates.get(source_currency)
        if rate is None:
            missing_rate_count += 1
            continue
        converted.append(row["midpoint"] * rate)

    inlier_values, outlier_count = _remove_iqr_outliers(converted)
    if missing_period_assumed:
        notes.append(
            "Salary period was absent, so those values were treated as annual. "
            "Hourly, monthly, weekly, fortnightly, and daily amounts use 2,080, 12, 52, 26, and 260 periods per year."
        )
    if invalid_count:
        notes.append(f"Skipped {invalid_count} invalid salary range(s) where the minimum exceeded the maximum.")
    if invalid_period_count:
        notes.append(f"Skipped {invalid_period_count} salary posting(s) with an unsupported pay period.")
    if missing_currency_count:
        notes.append(
            f"Skipped {missing_currency_count} salary posting(s) with no recognizable source currency."
        )
    if missing_rate_count:
        notes.append(
            f"Skipped {missing_rate_count} salary posting(s) because a source-to-{currency} exchange rate was unavailable."
        )
    if outlier_count:
        notes.append(
            f"Discarded {outlier_count} obvious salary outlier(s) outside the 1.5×IQR bounds."
        )
    notes.append(
        "Salary percentiles summarize each posting's annualized range midpoint; missing pay is excluded from the pay sample."
    )
    if rate_date:
        notes.append(f"Foreign exchange reference rates: Frankfurter daily rates dated {rate_date}.")

    disclosure_percent = (disclosed_count / len(postings) * 100) if postings else 0.0
    summary = {
        "currency": currency,
        "period": "annual",
        "posting_count": len(postings),
        "salary_disclosure_count": disclosed_count,
        "salary_disclosure_percent": round(disclosure_percent, 1),
        "salary_sample_count": len(inlier_values),
        "annual_salary_median": _rounded(median(inlier_values)) if inlier_values else None,
        "annual_salary_p25": _rounded(_percentile(inlier_values, 0.25)) if inlier_values else None,
        "annual_salary_p75": _rounded(_percentile(inlier_values, 0.75)) if inlier_values else None,
        "outliers_discarded": outlier_count,
        "exchange_rate_date": rate_date,
    }
    return summary, notes


def _fetch_conversion_rates(
    source_currencies: set[str], target_currency: str
) -> tuple[dict[str, float], str | None, str | None]:
    """Fetch one day's reference rates, returning source-to-target multipliers."""
    rates = {target_currency: 1.0}
    foreign_currencies = sorted(code for code in source_currencies if code != target_currency)
    if not foreign_currencies:
        return rates, None, None

    try:
        response = requests.get(
            FX_RATES_URL,
            params={"base": target_currency, "quotes": ",".join(foreign_currencies)},
            timeout=FX_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return rates, None, "Could not fetch foreign exchange rates; affected salaries were excluded."

    # The API returns rows of target-base rates; invert them to get source-to-target multipliers.
    if not isinstance(payload, list):
        return rates, None, "Foreign exchange data had an unexpected format; affected salaries were excluded."

    rate_date: str | None = None
    for row in payload:
        if not isinstance(row, dict):
            continue
        quote = str(row.get("quote", "")).upper()
        base = str(row.get("base", "")).upper()
        try:
            target_per_source = float(row.get("rate"))
        except (TypeError, ValueError):
            continue
        if base == target_currency and quote in foreign_currencies and target_per_source > 0:
            rates[quote] = 1 / target_per_source
            rate_date = rate_date or row.get("date")
    return rates, rate_date, None


def _posting_currency(posting: dict[str, Any]) -> str | None:
    """Prefer explicit posting currency, then use the country market's local currency."""
    raw = posting.get("salary_currency") or posting.get("currency")
    if raw:
        code = str(raw).strip().upper()
        return code if re.fullmatch(r"[A-Z]{3}", code) else None
    country = str(posting.get("country_code", "")).strip().lower()
    return COUNTRY_CURRENCIES.get(country)


def _normalize_period(value: Any, description: Any) -> str | None:
    """Map common pay-period labels to a supported period, using clear description clues."""
    if value:
        period = str(value).strip().lower().replace("per ", "").rstrip("s")
        if period in ANNUALIZATION_FACTORS:
            return period
        aliases = {
            "yr": "year",
            "mo": "month",
            "hrly": "hourly",
            "fortnight": "fortnight",
            "bi-weekly": "biweekly",
        }
        if period in aliases:
            return aliases[period]
        return None

    text = str(description or "").lower()
    explicit_periods = (
        ("hourly", r"\b(?:hourly\s+(?:pay|salary|rate)|per\s+hour|/\s*hour)\b"),
        ("monthly", r"\b(?:monthly\s+(?:pay|salary|rate)|per\s+month|/\s*month)\b"),
        ("weekly", r"\b(?:weekly\s+(?:pay|salary|rate)|per\s+week|/\s*week)\b"),
        ("daily", r"\b(?:daily\s+(?:pay|salary|rate)|per\s+day|/\s*day)\b"),
    )
    for period, pattern in explicit_periods:
        if re.search(pattern, text):
            return period
    return None


def _positive_number(value: Any) -> float | None:
    """Accept only finite positive salary values; malformed values become missing data."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _remove_iqr_outliers(values: list[float]) -> tuple[list[float], int]:
    """Use Tukey's 1.5×IQR fences only when enough data exists to define a spread."""
    if len(values) < 4:
        return values, 0
    lower_quartile = _percentile(values, 0.25)
    upper_quartile = _percentile(values, 0.75)
    spread = upper_quartile - lower_quartile
    if spread <= 0:
        return values, 0
    low_fence = lower_quartile - 1.5 * spread
    high_fence = upper_quartile + 1.5 * spread
    inliers = [value for value in values if low_fence <= value <= high_fence]
    return inliers, len(values) - len(inliers)


def _percentile(values: list[float], fraction: float) -> float:
    """Calculate a linearly interpolated percentile without a numerical dependency."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _rounded(value: float) -> float:
    """Keep serialized salary statistics readable while retaining cents."""
    return round(value, 2)

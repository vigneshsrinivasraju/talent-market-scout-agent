"""Compute posting volume, recency, and employer counts without an LLM."""

import math
import re
import unicodedata
from collections import Counter
from datetime import date, datetime, timezone
from typing import Any


def analyze_demand(
    postings: list[dict[str, Any]], as_of: date | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Summarize relevant posting volume, cumulative recency windows, and employers."""
    reference_date = as_of or datetime.now(timezone.utc).date()
    valid_postings = [posting for posting in postings if isinstance(posting, dict)]
    employer_counts: Counter[str] = Counter()
    employer_names: dict[str, str] = {}
    last_7_days = 0
    last_14_days = 0
    last_30_days = 0
    older_than_30_days = 0
    unknown_date = 0
    future_date = 0
    missing_employer = 0

    for posting in valid_postings:
        company = str(posting.get("company") or "").strip()
        if company:
            employer_key = _employer_key(company)
            employer_counts[employer_key] += 1
            employer_names.setdefault(employer_key, company)
        else:
            missing_employer += 1

        created_date = _parse_created_date(posting.get("created"))
        if created_date is None:
            unknown_date += 1
            continue

        age_days = (reference_date - created_date).days
        if age_days < 0:
            future_date += 1
            continue
        # Windows are cumulative and include a posting exactly N days old.
        if age_days <= 7:
            last_7_days += 1
        if age_days <= 14:
            last_14_days += 1
        if age_days <= 30:
            last_30_days += 1
        else:
            older_than_30_days += 1

    top_employers = [
        {"company": employer_names[key], "count": count}
        for key, count in sorted(
            employer_counts.items(),
            key=lambda item: (-item[1], employer_names[item[0]].casefold()),
        )[:10]
    ]
    summary = {
        "relevant_posting_count": len(valid_postings),
        "as_of_date": reference_date.isoformat(),
        "recency": {
            "last_7_days": last_7_days,
            "last_14_days": last_14_days,
            "last_30_days": last_30_days,
            "older_than_30_days": older_than_30_days,
            "unknown_date": unknown_date,
            "future_date": future_date,
        },
        "top_employers": top_employers,
        "postings_without_employer": missing_employer,
    }

    notes = [
        "Recency counts are cumulative: the last-7-day postings are also included in the 14- and 30-day counts."
    ]
    if unknown_date:
        notes.append(f"{unknown_date} relevant posting(s) had no parseable created date.")
    if future_date:
        notes.append(f"Excluded {future_date} future-dated posting(s) from recency windows.")
    if missing_employer:
        notes.append(f"{missing_employer} relevant posting(s) had no employer name for the top-employer ranking.")
    return summary, notes


def _parse_created_date(value: Any) -> date | None:
    """Parse Adzuna ISO timestamps plus date-only or Unix timestamp values safely."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        return value
    else:
        text = str(value).strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                timestamp = float(text)
                if not math.isfinite(timestamp):
                    return None
                # Millisecond timestamps have 13 digits; datetime expects seconds.
                if abs(timestamp) >= 100_000_000_000:
                    timestamp /= 1000
                parsed = datetime.fromtimestamp(timestamp, tz=timezone.utc)
            except (OverflowError, OSError, TypeError, ValueError):
                return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).date()


def _employer_key(value: str) -> str:
    """Group employer name variants by case and spacing while preserving display text."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", normalized).strip()

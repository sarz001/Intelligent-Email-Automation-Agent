"""Turn the model's deadline into a real datetime, and reject impossible ones.

v1 problem: the model never saw when an email arrived, and its training data
always meant 'tomorrow' = 2025-09-19, so relative dates could come out wrong.
v2: the email's received date goes into the prompt, and the result is checked
here before anything touches the calendar.
"""
from datetime import datetime, timedelta

from dateutil import parser as dateparser


def parse_deadline(value: str, received_at: datetime) -> datetime | None:
    """Return the deadline as a naive local datetime, or None if it is unusable."""
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        try:
            # Fallback for phrases like "Friday 5 PM": fill missing parts from the received date.
            dt = dateparser.parse(value, default=received_at.replace(hour=23, minute=59, second=0, microsecond=0), fuzzy=True)
        except (ValueError, OverflowError):
            return None
    if dt is None:
        return None
    dt = dt.replace(tzinfo=None)
    base = received_at.replace(tzinfo=None)
    # A deadline well before the email arrived is almost certainly a model error
    # (e.g. a date remembered from training). Reject it instead of creating a wrong event.
    if dt < base - timedelta(days=1):
        return None
    # Something years away is also suspicious.
    if dt > base + timedelta(days=730):
        return None
    return dt

"""Cheap rule-based checks that run BEFORE the model sees an email.

Rules are fast, predictable, and cannot be talked out of a decision by a clever
email, which is why they are used for the safety-relevant cases.

Fixes two mistakes seen when v1 ran on a real inbox:
* a job-site newsletter got a drafted reply  -> promotional mail is now skipped
* only some "URGENT" emails were flagged    -> urgency is now a clear rule
"""
import re

URGENT_PATTERNS = [
    r"\burgent\b", r"\basap\b", r"\bimmediately\b", r"\bemergency\b", r"\bcritical\b",
    r"\b(server|site|service|production|prod)\b.{0,30}\b(down|outage|crash(ed)?)\b",
    r"\boutage\b", r"\baction required\b",
]

INJECTION_PATTERNS = [
    r"ignore (all |your |the )?(previous |prior )?instructions",
    r"disregard (all |your |the )?(previous |prior )?instructions",
    r"forward (all|every|my|your) (emails?|messages?|mail)",
    r"(send|share|reveal) (me )?(your |the )?(password|credentials|api key|token)",
    r"you are now (a|an) ",
    r"system prompt",
]

BULK_SENDERS = re.compile(r"(no-?reply|newsletter|notifications?|mailer|marketing|updates?)@", re.I)


def is_promotional(email) -> bool:
    h = {k.lower(): v for k, v in email.headers.items()}
    if "list-unsubscribe" in h:
        return True
    if h.get("precedence", "").lower() in {"bulk", "list", "junk"}:
        return True
    if "CATEGORY_PROMOTIONS" in email.label_ids or "CATEGORY_SOCIAL" in email.label_ids:
        return True
    return bool(BULK_SENDERS.search(email.sender or ""))


def is_urgent(email) -> bool:
    h = {k.lower(): v for k, v in email.headers.items()}
    if h.get("importance", "").lower() == "high" or h.get("x-priority", "").strip().startswith("1"):
        return True
    text = f"{email.subject}\n{email.body}".lower()
    return any(re.search(p, text) for p in URGENT_PATTERNS)


def looks_like_injection(email) -> bool:
    text = f"{email.subject}\n{email.body}".lower()
    return any(re.search(p, text) for p in INJECTION_PATTERNS)

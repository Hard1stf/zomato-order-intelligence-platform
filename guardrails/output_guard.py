"""Remove unapproved links and mask common personal-data formats."""

import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = {"support.example.com"}
URL = re.compile(r"(?:https?://|www\.)[^\s<>\[\]()]+", re.I)
EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){15}\d(?![\d-])")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")


def sanitize(text):
    def filter_url(match):
        raw = match.group(0).rstrip(".,;:!?")
        suffix = match.group(0)[len(raw):]
        try:
            parsed = urlsplit(raw if "://" in raw else "https://" + raw)
            # Disallow embedded credentials and similar-looking hostnames.
            if parsed.hostname in ALLOWED_DOMAINS and not parsed.username and parsed.scheme in {"http", "https"}:
                return raw + suffix
        except ValueError:
            pass
        return "[LINK REMOVED]" + suffix

    text = URL.sub(filter_url, text)
    text = EMAIL.sub("[EMAIL MASKED]", text)
    text = CARD.sub("[CARD MASKED]", text)
    return PHONE.sub("[PHONE MASKED]", text)

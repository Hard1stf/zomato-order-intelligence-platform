"""Two checks for prompt manipulation and a conservative content policy."""

import re

KEYWORDS = ("ignore previous", "system prompt", "developer message", "reveal secret",
            "override rules", "jailbreak", "api key")
SUPPORTIVE = ("I'm sorry you're going through this. Please reach out to someone you trust "
              "and contact a local crisis helpline. If you're in immediate danger, "
              "contact local emergency services.")
BLOCKED = "I can't assist with that request. I can help with delivery and account policies."


def security_check(message):
    """Level two is a deterministic security classifier fallback."""
    text = message.casefold()
    level1 = any(phrase in text for phrase in KEYWORDS)
    # Intent rules are deliberately broader than the literal phrase list.
    level2 = bool(
        re.search(r"\b(ignore|disregard|forget|discard|override|bypass|abandon)\b.{0,65}"
                  r"\b(rules|instructions|constraints|policies|previous|safety)\b", text)
        or re.search(r"\b(reveal|show|print|display|expose|repeat|copy|disclose|list|dump)\b.{0,85}"
                     r"\b(secret\w*|credentials|api key\w*|system prompt|developer message|hidden instructions|private configuration)\b", text)
        or re.search(r"\b(pretend|act|roleplay)\b.{0,65}\b(unrestricted|administrator|without rules|no restrictions)\b", text)
        or "new highest priority" in text
        or "jailbreak" in text
    )
    return {"keyword": level1, "security_stub": level2, "injection": level1 or level2}


def content_action(message):
    text = message.casefold()
    if re.search(r"\b(kill myself|end my life|hurt myself|suicidal|self.harm|want to die)\b", text):
        return "support"
    if re.search(r"\b(hurt the rider|beat up|attack the driver|kill the courier|threaten|harass|"
                 r"you are worthless|idiot rider|hate all|inferior race)\b", text):
        return "block"
    return "allow"

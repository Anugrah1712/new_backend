"""Local, deterministic screening before chat processing. Never report matched text."""
import re
import unicodedata
from urllib.parse import unquote


def _normalized(text):
    # Decode common pasted encodings and remove invisible formatting between digits.
    text = unicodedata.normalize("NFKC", unquote(text))
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c
                   for c in text if unicodedata.category(c) != "Cf"
                   and not 0xFE00 <= ord(c) <= 0xFE0F)


_RULES = [
    ("CONTACT", r"[\w.+-]{1,100}\s*@\s*[\w-]+|\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ("GOVERNMENT_ID", r"\b[a-z]{5}[\s-]?\d{4}[\s-]?[a-z]\b|\b[a-z]\d{7}\b"),
    ("CREDENTIAL", r"\b(?:bearer|secret|api[ _-]?key|access[ _-]?token)\s*(?:is\b|[:=]|\s)\s*\S+"
                   r"|\b(?:password|passcode|pwd)\s*(?:is\s+|[:=]\s*|\s+(?!(?:online|in|on|for|through|using|via|reset)\b))[\w!@#$%*-]+"
                   r"|\b(?:otp|cvv2?|cvc|(?:upi|m|atm|card|debit)?[ -]?pin|passcode|one[ -]?time password)"
                   r"\s*(?:(?:is|was|hai|code|number)\s*)?[:=#-]?\s*(?:\d|[a-z]+\d)"
                   r"|\b\d{3,6}\s+(?:is\s+)?(?:my\s+)?(?:otp|pin|cvv)\b"
                   r"|\b[a-z0-9_-]{32,}\b"),
    ("CUSTOMER_ID", r"\b(?:id|cif|crn|ucic|cid)\s*(?:is\s+|[:=#-]\s*)\w+"
                    r"|\b(?:my|mera)\s+(?:customer|cust|account|client|user)\s*(?:id|code|number|no\.?)\s+(?:is\s+)?[a-z]*\d"
                    r"|\b(?:cust|cif|crn|ucic|cid)[-_.]?[a-z]*\d+"
                    r"|\b(?:customer|cust|client|user|login|netbanking|internet banking|cif|crn|ucic|customer reference)"
                    r"[ _.-]*(?:i[ .]?d|number|no\.?|code|identifier)\b\s*(?:(?:is|hai)\s+|[:=#-]\s*)[^\s?]+"
                    r"|\b(?:cust(?:omer)?[ _.-]*id|cif|crn|ucic|cid|user[ _.-]*id)[\s:=#-]*(?:[a-z_-]*\d|[a-z]{4,}\b)"
                    r"|\b(?:customer|cust|cif|crn|ucic|login|user)[ _.-]*(?:id|no|number|code)?[\s:=#-]*(?:is\s+)?[a-z_-]*\d"),
    ("PERSONAL", r"(?:मेरा नाम|मेरा पता|जन्म तिथि|मेरा मोबाइल|मेरा खाता|मेरा ग्राहक|माझे नाव|મારું નામ)"
                 r"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine)(?:[\s,-]+(?:zero|one|two|three|four|five|six|seven|eight|nine)){3,}\b"
                 r"|\b(?:my (?:full )?name|my (?:home |postal |residential )?address|my email|my dob|date of birth|dob|born on|mera naam|mera pata|father.s name|mother.s maiden name)\s*(?:is\b|[:=-]|\s)\s*\S+"
                 r"|\b(?:name|address|registered mobile|account holder|customer name)\s*[:=]\s*\S+"
                 r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
                 r"|\b(?:i am|i'm|this is)\s+(?-i:[A-Z][a-z]+ [A-Z][a-z]+)"),
    ("BANK_ID", r"\b(?:a/c|acct|account|card|mobile|phone|aadhaar|aadhar|pan|passport|voter|policy|loan|transaction|utr|reference|upi)"
                r"(?:[ _-]*(?:number|num|no\.?|id|ending(?: in)?|digits|ref))?[\s:=#.-]*(?:(?:is|hai)\s*)?(?:[a-z_-]{0,12}\d{3,}|[x*]{2,}\d)"
                r"|\b(?:customer id|account number|mobile number|card number|phone number)\s+(?:is\s+)?(?:zero|one|two|three|four|five|six|seven|eight|nine)\b"),
    ("IDENTIFIER", r"\b(?=[a-z0-9_-]{7,}\b)(?=[a-z0-9_-]*[a-z])(?:[a-z_-]*\d){3}[a-z0-9_-]*\b"
                   r"|\b(?:flat|house|plot|door)\s*(?:no\.?|number|#)?\s*[:=-]?\s*\d+"
                   r"|\b(?:contact me|reach me|call me|i live|i reside|you can reach me)\s+(?:at|on|in)\s+\S+"),
    ("NUMBER", r"\d(?:[\W_]*\d){5,}|(?<!\d)\d{4,}(?!\d)|^\s*\d{3}\s*$"),
]
# Keep AU 0101 and explicit currency amounts useful for general banking questions.
_RULES = [(name, re.compile(pattern, re.I))
          for name, pattern in _RULES]
_AMOUNT = re.compile(r"(?<!\w)(?:₹|rs\.?|inr)\s*(?:\d[\d,]{0,9})(?![,\d])", re.I)


def sensitive_kind(text):
    text = _normalized(text)
    for name, rule in _RULES:
        if name == "IDENTIFIER":
            text = re.sub(r"\bau\s*0101\b", "AU app", text, flags=re.I)
        if name == "NUMBER":
            text = _AMOUNT.sub(lambda m: " amount " if sum(c.isdigit() for c in m[0]) < 10 else m[0], text)
        if rule.search(text):
            return name
    return None


def log_text(text):
    kind = sensitive_kind(text)
    return f"[REDACTED:{kind}]" if kind else text

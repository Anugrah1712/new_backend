"""Presentation-only conversation policy. Never supplies financial facts."""
import re

_DISCLAIMER_LINE = re.compile(r"(?im)(?:^[ \t]*|(?<=[.!?])[ \t]+)(?:[-•][ \t]+)?disclaimer[ \t]*:[^\r\n]*")


def strip_answer_disclaimer(text):
    return _DISCLAIMER_LINE.sub("", text).strip()

def _norm(value):
    return re.sub(r"\s+", " ", str(value or '').strip().lower())


_IDENTITY_QUESTION = re.compile(
    r"(?:name|who (?:are|r) (?:you|u)|what are you|what(?:'s| is) your name|your name|"
    r"what (?:should|can) i call you|(?:please )?introduce yourself|"
    r"(?:are you|is this) (?:auro|chat\s*gpt|an ai(?: assistant)?))"
)
_HINDI_LANGUAGE_REQUEST = re.compile(
    r"(?:(?:kya )?(?:(?:aap|tum) )?hindi (?:me|mein|mai|mae|main) "
    r"(?:baat kar sakte (?:ho|hain)|bol sakte (?:ho|hain)|baat karo|jawab (?:do|dijiye))"
    r"|(?:can (?:you|we) (?:speak|talk|chat)|please (?:reply|answer)|reply|answer) in hindi)"
)
_PROVIDER_IDENTITY = re.compile(
    r"\b(?:chat[\s-]*gpt|openai(?:['’]s)?\s+(?:assistant|chatbot|model))\b",
    re.I,
)


def identity_answer(language):
    if language == "hi":
        return "मैं Auro हूँ, AU SFB का वर्चुअल असिस्टेंट।"
    if language == "hi-Latn":
        return "Main Auro hoon, AU SFB ka virtual assistant."
    return "I’m Auro, AU SFB’s virtual assistant."


def identity_reply(question, language):
    q = _norm(question).replace("’", "'").rstrip(" ?!.")
    if re.fullmatch(r"(?:tum|aap) (?:kaun|kon) (?:ho|hain)", q):
        return identity_answer("hi-Latn")
    if re.fullmatch(r"(?:आप|तुम) कौन (?:हैं|हो)", q):
        return identity_answer("hi")
    if _IDENTITY_QUESTION.fullmatch(q):
        return identity_answer(language)
    return None


def language_support_reply(question):
    q = _norm(question).rstrip(" ?!.।")
    if _HINDI_LANGUAGE_REQUEST.fullmatch(q):
        return "Haan, aap AU SFB se juda sawaal Hindi mein pooch sakte hain.", "hi-Latn"
    if re.fullmatch(r"(?:क्या )?(?:आप )?हिंदी में (?:बात कर सकते हैं|जवाब दे सकते हैं|जवाब दीजिए)", q):
        return "हाँ, आप AU SFB से जुड़ा सवाल हिंदी में पूछ सकते हैं।", "hi"
    return None


def enforce_assistant_identity(answer, language):
    if _PROVIDER_IDENTITY.search(answer):
        return identity_answer(language)
    return answer


def contextual_opening(question, language='en'):
    """Acknowledge a clearly stated circumstance; no financial claims."""
    q = _norm(question)
    if language != 'en':
        return ''  # Let the multilingual response model express empathy naturally.
    if re.search(r"\b(?:raise|file|make|lodge|submit) (?:a|my) complaint\b", q):
        return "I’m sorry to hear something went wrong."
    if re.search(r"\b(birthday|bday|b-day)\b", q):
        return "Happy birthday! 🎉 Wishing you a wonderful day."
    if re.search(r"\b(wedding|getting married|marriage ceremony)\b", q) and re.search(r"\b(my|i am|i'm|our)\b", q):
        return "Congratulations on your upcoming celebration!"
    if re.search(r"\b(lost my job|laid off|job loss)\b", q):
        return "I'm sorry you're going through a difficult time."
    if re.search(r"\b(frustrated|fed up|very upset|terrible experience|useless app)\b", q):
        return "I understand how frustrating that must be. I'll do my best to help."
    return ''

def finalize_answer(answer, question, language='en'):
    """Preserve the Related Pages section and add a contextual opener when needed."""
    if not isinstance(answer, str):
        return answer
    pieces = re.split(r'(?im)^\s*Related search results\s*:\s*$', answer, maxsplit=1)
    body = pieces[0].strip()
    if not body:
        return answer
    # Avoid double greetings when the model already acknowledges the milestone.
    opener = contextual_opening(question, language)
    if opener and not re.search(r'(?i)\b(happy birthday|congratulations|sorry you|sorry to hear|understand how frustrating)\b', body[:220]):
        body = opener + '\n\n' + body
    return body + ('\n\nRelated search results:\n' + pieces[1].strip() if len(pieces) > 1 else '')


# Conversation-level controls are intentionally independent of financial retrieval.
# They prevent an insulting one-word message being misclassified as out-of-scope.
_ABUSE = re.compile(
    r"(?i)(?<!\w)(?:asshole|bastard|fuck(?:ing|er)?|motherfucker|"
    r"bsdk|bhosdike|bhosdi(?:ke)?|madarchod|mc|behenchod|bc|"
    r"chutiya|chut|gaand|gandu|saale|harami|kamina)(?!\w)"
)
_BANKING_WORDS = re.compile(
    r"(?i)\b(?:loan|personal\s+loan|pl|cc|fd|account|bank|card|emi|upi|"
    r"pin|mpin|interest|rate|deposit|transfer|balance|kyc|payment|apply)\b"
)

_PRODUCT_ABBREVIATIONS = {
    "pl": "personal loan",
    "cc": "credit card",
    "fd": "fixed deposit",
    "odfd": "overdraft against fixed deposit",
    "amb": "average monthly balance",
    "noc": "no objection certificate",
}
_PRODUCT_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:" + "|".join(_PRODUCT_ABBREVIATIONS) + r")\b", re.I,
)


def expand_product_abbreviations(question):
    expanded = _PRODUCT_ABBREVIATION_PATTERN.sub(
        lambda match: _PRODUCT_ABBREVIATIONS[match.group().lower()],
        question,
    )
    return re.sub(r"\bloans? for personal use\b", "personal loan", expanded, flags=re.I)

_SOCIAL = re.compile(
    r"(?i)^\s*(?:hi|hii+|hey+|hello|yo|sup|what'?s\s*up|whatsup|"
    r"how(?:'s| is)\s*it\s*going|how\s*are\s*you(?:\s*doing)?|"
    r"hi[,! ]+what'?s\s*up|hey[,! ]+what'?s\s*up|"
    r"hello[,! ]+how\s*are\s*you|thanks|thank\s*you|good\s*morning|"
    r"good\s*evening|good\s*night)\s*[?!.]*\s*$"
)

def is_casual_social(question):
    q = str(question or '').strip()
    return bool(_SOCIAL.fullmatch(q)) and not _BANKING_WORDS.search(q)


def social_reply(question):
    q = _norm(question).replace("’", "'").rstrip(" ?!.")
    if re.fullmatch(
        r"(?:(?:today is|it's|it is) )?my (?:birthday|bday|b-day)(?: today)?", q
    ):
        return contextual_opening(q)
    if not is_casual_social(q):
        return None
    if re.search(r"\b(?:what'?s\s*up|sup)\b", q):
        return "Hey! I’m here if you need a hand."
    if re.search(r"\bhow\b", q):
        return "I’m doing well, thanks for asking! How can I help you today?"
    if re.fullmatch(r"thanks|thank\s*you", q):
        return "You’re welcome!"
    if q == "good night":
        return "Good night! Take care."
    return "Hi! How can I help you today?"


def scope_redirect(language):
    if language == "hi":
        return "मैं AU Bank के खातों, कार्ड, जमा और लोन से जुड़े सवालों में मदद कर सकता हूँ। आप क्या जानना चाहेंगे?"
    if language == "hi-Latn":
        return "Main AU Bank ke accounts, cards, deposits aur loans ke sawalon mein madad kar sakta hoon. Aap kya jaanna chahenge?"
    return "I can help with AU Bank questions about accounts, cards, deposits, and loans. What would you like to know?"


def clearly_outside_bank_scope(question):
    q = _norm(question).rstrip(" ?!.")
    return bool(re.fullmatch(
        r"(?:(?:who is|who's|name) (?:the )?(?:pm|prime minister) of (?:india|bharat)|"
        r"(?:(?:what is|what's|explain|tell me about) )?(?:ondc|open network for digital commerce))",
        q,
    ))


def opening_reply(question, language):
    q = _norm(question)
    if not _BANKING_WORDS.search(q) and re.search(
        r"\b(?:(?:make|get|bring|brew)\s+(?:me\s+)?|where(?:'s| is)\s+)"
        r"(?:(?:a|my|some|the)\s+)?(?:cup\s+of\s+)?(?:coffee|tea)\b", q
    ):
        return scope_redirect(language)
    return None

def conversational_guardrail(question, language='en'):
    """Handle standalone insults consistently; don't override real banking help requests."""
    q = _norm(question)
    if not _ABUSE.search(q) or _BANKING_WORDS.search(q):
        return None
    return respectful_reply(language)


def respectful_reply(language):
    if language == 'hi-Latn':
        return ("Main madad ke liye yahan hoon. Kripya baat-cheet mein samman banaye "
                "rakhein. Agar koi dikkat hai, bataiye—main madad karne ki koshish karunga.")
    if language == 'hi':
        return ("मैं आपकी मदद के लिए यहाँ हूँ। कृपया बातचीत सम्मानजनक रखें। "
                "अगर कोई परेशानी है, तो बताइए—मैं मदद करने की कोशिश करूँगा।")
    return "Please keep our conversation respectful. I’m here to help with AU SFB questions."

"""Direct answers for common journeys backed by AU SFB's public pages."""

import re
from dataclasses import dataclass


SITE = "https://www.au.bank.in"
CARDS_PATH = "/personal-banking/credit-cards"
PERSONAL_LOAN_PATH = "/personal-banking/personal-loan"
APP_FAQ = SITE + "/personal-banking/digital-banking/au-0101-mobile-banking-app/faqs"
NETBANKING_FAQ = SITE + "/personal-banking/digital-banking/au-0101/au-0101-netbanking/faqs"
CARD_APPLICATION_GUIDE = SITE + "/apply-now/personal/cards"
CARD_APPLICATION = "https://cconboarding.au.bank.in/auccself/"
CARD_APPLICATION_STATUS = "https://cconboarding.au.bank.in/application_status/"
LOAN_APPLICATION = "https://pl.au.bank.in/s/"
BUSINESS_LOANS = SITE + "/personal-banking/loans/micro-business-loan"
WORKING_CAPITAL_LOANS = SITE + "/business-banking/working-capital-loans"
VISA_DEBIT_CARD = SITE + "/personal-banking/debit-cards/visa-platinum-debit-card"
VISA_CREDIT_CARD = SITE + "/blogs/how-to-add-au-visa-credit-card-to-google-pay-or-samsung-pay"

_BRAND = re.compile(r"\bAU\s+(?:Small\s+Finance\s+Bank(?:\s+Limited)?|Bank)\b", re.I)
_SERVICE = re.compile(
    r"\b(?:status|track\w*|block\w*|replac\w*|activat\w*|upgrad\w*|cancel\w*|reset\w*|"
    r"statement|repay\w*|pay\w*\s+(?:my|the)?\s*bill|redeem\w*|foreclos\w*|"
    r"disput\w*|fraud|unauthori[sz]ed|missed\s+payment|pin|lost\s+(?:my\s+)?card)\b", re.I
)
_APPLICATION = re.compile(r"\b(?:apply\w*|application\s+process|how\s+(?:can|do)\s+i\s+get|sign\s+up)\b", re.I)
_CARD = re.compile(r"\b(?:credit\s*cards?|cc)\b", re.I)
_LOAN = re.compile(r"\b(?:personal\s+loans?|pl)\b", re.I)
_OVERVIEW = r"(?:(?:please\s+)?(?:tell me about|let me know about|what is|what are|what's|explain)\s+)?(?:au(?:\s+sfb)?[’']?s?\s+)?"
_PERSONAL_LOAN_REQUEST = re.compile(r"i (?:need|want|would like) (?:an? )?(?:pl|personal loan)(?: please)?")


def customer_brand(text):
    return _BRAND.sub("AU SFB", text)


def action(label, name, url):
    return {"label": label, "action": name, "url": url}


@dataclass
class Journey:
    answer: str
    sources: tuple[str, ...]
    actions: tuple[dict, ...]
    topic: str | None = None


def customer_journey(question, products):
    q = " ".join(question.lower().split())
    overview = q.rstrip(" ?!.")
    if re.search(r"\b(?:careers?|job\s+(?:openings?|vacanc\w*|opportunities|application)|"
                 r"jobs\b(?!\s+(?:report|data|market))|hiring|internships?|work\s+(?:for|at|with)\s+"
                 r"(?:you|au\b)|apply\s+for\s+(?:a\s+)?job)\b", q):
        url = SITE + "/careers"
        return Journey("Explore open roles and career programmes on our AU SFB Careers page.",
                       (url,), (action("View Careers", "view_careers", url),))

    if re.search(r"\b(?:complaints?|complain)\b", q) and (
        re.search(r"\b(?:raise|file|lodge|submit|register|report|make|escalat\w*|track\w*|check|status)\b", q)
        or re.search(r"\b(?:i have a|customer|banking|my)\s+complaint\b|\b(?:where|how)\b.*\bcomplain\b", q)
        or re.search(r"\b(?:want|need|would like) to complain\b", q)
        or q.rstrip(" ?.!") in {"complaint", "complaints"}
    ) and not re.search(r"\b(?:police|lea|ncrp|law enforcement)\b", q):
        url = SITE + "/support/contact-us/raise-complaint"
        if re.search(r"\b(?:escalat\w*|unresolved)\b", q):
            answer = "If our first response did not resolve your complaint, use the escalation contacts on our Raise a Complaint page. Start with the Regional Nodal Officer."
            cta = action("View Escalation Contacts", "view_complaint_escalation", url)
        elif re.search(r"\b(?:status|track\w*|check)\b", q):
            answer = "To follow up on a complaint you’ve already submitted, contact our Customer Care team with your complaint reference number."
            cta = action("Call Customer Care", "call_customer_care", "tel:180012001200")
        else:
            opening = "I’m sorry to hear something went wrong."
            if not re.match(r"^(?:please\s+)?(?:how|where)\b", q):
                opening += " Could you tell me what happened so I can guide you?"
            answer = (
                opening + " To raise a complaint with us, open our "
                "Raise a Complaint page and select the complaint or feedback form. You can also call "
                "our Customer Care team at 1800 1200 1200 or email customercare@aubank.in."
            )
            cta = action("Raise a Complaint", "raise_complaint", url)
        return Journey(answer, (url,), (cta,))

    cheque_book = bool(re.search(r"\b(?:cheque|check)[\s-]*books?\b", q))
    if cheque_book and not re.search(
        r"\b(?:status|track\w*|lost|stolen|stop|cancel\w*|fees?|charges?|cost|"
        r"delay\w*|haven.t received|not received|never (?:arrived|received))\b", q
    ) and (re.search(r"\b(?:new|request\w*|order|apply|get|need|want|reorder|issue|replace)\b", q)
           or re.fullmatch(r"(?:cheque|check)[\s-]*books?", overview)):
        return Journey(
            "To request a new cheque book, sign in to AU 0101 NetBanking and open "
            "Service Request → Cheque Services. Enter and confirm the details, then submit "
            "your request. The bank will send the cheque book to your communication address.",
            (NETBANKING_FAQ,), (action("View Cheque Book Steps", "view_cheque_book_steps", NETBANKING_FAQ),),
            "cheque_book",
        )

    # Use the current product first. Carry a product forward for short follow-ups.
    debit = bool(re.search(r"\bdebit\b", q))
    card = bool(_CARD.search(q) or (not debit and re.search(r"\b(?:your|our|au|best)\s+cards?\b|\bwhich cards? (?:do you offer|should i get)\b", q)))
    loan = bool(_LOAN.search(q))
    if not (card or loan or debit or cheque_book) and len(q.split()) <= 12:
        if re.search(r"\b(?:it|one|them|new\s+customer|existing\s+customer|ntb)\b", q) or re.match(
            r"^(?:and|what about|how about|how (?:can|do) i|apply|what if|emi|lounge|travel|dining|shopping|rewards?)\b", q
        ):
            card = products == ["credit_card"]
            loan = products == ["au_personal_loan"]

    if debit or (card and loan):
        return None

    if card and re.search(r"\b(?:emi\w*|instal+ments?)\b", q) and not re.search(
        r"\b(?:cancel\w*|foreclos\w*|missed|charg\w*|rates?|interest|fee\w*|track\w*|existing\s+emis?)\b", q
    ):
        url = SITE + CARDS_PATH + "/convert-to-emi"
        return Journey(
            "Yes. With Xpress EMI, you can convert eligible purchases on our credit cards into monthly instalments. "
            "In AU 0101, go to Credit Card → Xpress EMI, choose your card and select an eligible purchase. "
            "Review the available tenure, interest and fees before confirming.",
            (url,), (action("View Xpress EMI", "view_xpress_emi", url),), "credit_card",
        )

    if card and re.search(r"\bapplication\b", q) and re.search(r"\b(?:status|track\w*)\b", q):
        return Journey(
            "You can check the progress of an application you’ve already submitted on our Credit Card "
            "Application Status page. Follow the prompts to find your application.",
            (CARD_APPLICATION_GUIDE,),
            (action("Track Application", "track_credit_card_application", CARD_APPLICATION_STATUS),),
            "credit_card",
        )

    if _SERVICE.search(q) or re.search(r"\b(?:debit|secured|business|commercial|corporate)\s+(?:credit\s+)?cards?\b", q):
        return None

    if card and (_APPLICATION.search(q) or re.search(r"\b(?:ntb|new.to.bank|new customer|existing customer)\b", q)):
        ntb = bool(re.search(r"\b(?:ntb|new.to.bank|new customer|non.customer|don.t have an account)\b", q))
        existing = bool(re.search(r"\b(?:existing customer|already (?:bank|have an account)|pre.approved)\b", q))
        sections = []
        if ntb or not existing:
            sections.append("New to AU SFB\nChoose a card on our website, select Apply Now and follow the application and identity verification steps. You can also start through the AU 0101 app.")
        if existing or not ntb:
            sections.append("Existing AU SFB customers\nSign in to AU 0101 and check Offers for a pre-approved card. If you don’t see one, open Credit Card → Apply Now and follow the steps to submit your application.")
        actions = []
        if ntb or not existing:
            actions.append(action("Apply Now", "apply_credit_card", CARD_APPLICATION))
        if existing or not ntb:
            actions.append(action("View AU 0101 Steps", "view_credit_card_app_steps", APP_FAQ))
        actions.append(action("Compare Credit Cards", "compare_credit_cards", SITE + CARDS_PATH))
        return Journey("\n\n".join(sections), (CARD_APPLICATION_GUIDE, APP_FAQ), tuple(actions), "credit_card")

    loan_application = _APPLICATION.search(q) or _PERSONAL_LOAN_REQUEST.fullmatch(overview)
    if loan and (loan_application or re.fullmatch(
        _OVERVIEW + r"(?:(?:our|your) )?(?:personal loans?|pl)", overview
    )) and not re.search(r"\b(?:rates?|eligib\w*|documents?|charges?|fees?)\b", q):
        url = SITE + PERSONAL_LOAN_PATH
        if loan_application:
            answer = (
                "You can start a personal loan application on our website. Enter your details and follow "
                "the eligibility and document verification steps. If you already bank with us, sign in to "
                "AU 0101 to apply or check for a pre-approved offer. Review the interest rate, fees and "
                "repayment terms before submitting."
            )
        else:
            answer = (
                "Our personal loan is unsecured, so you don’t need to provide collateral. The loan amount, "
                "interest rate and repayment tenure depend on eligibility. If you already bank with us, "
                "you can also check for a pre-approved offer in AU 0101."
            )
        return Journey(answer, (url,), (
            action("Apply Now", "apply_personal_loan", LOAN_APPLICATION),
            action("View Personal Loan Details", "view_personal_loan", url),
        ), "au_personal_loan")

    return None

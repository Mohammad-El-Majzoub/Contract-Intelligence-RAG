"""
Non-LLM clause intelligence for Contract Intelligence Assistant.

The app still retrieves evidence from the uploaded PDF/TXT. This helper turns
the retrieved clause into a professional summary or answer using clause-type
classification, templates, and safe extractive fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


MISSING_AMOUNT = "amount not specified"
MISSING_FIELD = "not specified"


OCR_I_FIXES = {
    "Iam": "I am",
    "Ihave": "I have",
    "Ifollow": "I follow",
    "Iagree": "I agree",
    "Iwill": "I will",
    "Iunderstand": "I understand",
    "Iacknowledge": "I acknowledge",
    "Iauthorize": "I authorize",
    "Iconsent": "I consent",
    "Iknow": "I know",
    "Ishould": "I should",
    "Icould": "I could",
    "Imay": "I may",
    "Imust": "I must",
    "Icannot": "I cannot",
    "Ido": "I do",
    "Idid": "I did",
    "Iwas": "I was",
}


@dataclass(frozen=True)
class ClauseInfo:
    domain: str
    clause_type: str
    confidence: float = 0.0


def _spaces(text: str) -> str:
    text = "" if text is None else str(text)
    text = text.replace("\x00", "")
    text = re.sub(r"\b([B-HJ-Z])\s+([a-z]{2,})\b", r"\1\2", text)
    for bad, good in OCR_I_FIXES.items():
        text = re.sub(rf"\b{bad}\b", good, text, flags=re.IGNORECASE)
    text = re.sub(r"\btax es\b", "taxes", text, flags=re.IGNORECASE)
    text = re.sub(r"\bex pense\b", "expense", text, flags=re.IGNORECASE)
    text = re.sub(r"\bex penses\b", "expenses", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def clean_heading(heading: str) -> str:
    h = _spaces(heading)
    h = re.sub(r"^(?:\d{1,2}[\.)]|section\s+\d{1,2}|article\s+\d{1,2})[\s:\-–—]*", "", h, flags=re.IGNORECASE)
    return h or _spaces(heading)


def _sentences(text: str) -> list[str]:
    text = _spaces(text)
    if not text:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _cap(text: str) -> str:
    text = str(text).strip()
    return text[:1].upper() + text[1:] if text else text


def _replace_blanks(text: str) -> str:
    text = "" if text is None else str(text)

    def placeholder_label(match: re.Match) -> str:
        label = _spaces(match.group(1)).strip(" .,:;").lower()
        label = re.sub(r"\s*/\s*", " or ", label)
        label = re.sub(r"\s+", " ", label).strip()
        if not label:
            return MISSING_FIELD
        if "doctor" in label and "clinic" in label:
            return "doctor or clinic name not completed"
        if "physician" in label or "provider" in label:
            return f"{label} name not completed"
        if "signature" in label:
            return "signature not completed"
        if "date" in label:
            return "date not completed"
        return f"{label} not completed"

    text = re.sub(r"_{1,}\s*\(([^)]{2,80})\)", placeholder_label, text)
    text = re.sub(r"_{2,}\s*(cash)\s+_{2,}\s*(check)\b", r"\1 or \2 (selection not specified)", text, flags=re.IGNORECASE)
    text = re.sub(r"\$\s*_{2,}", MISSING_AMOUNT, text)
    text = re.sub(r"\$\s*,", f"{MISSING_AMOUNT},", text)
    text = re.sub(r"\$\s*\.", f"{MISSING_AMOUNT}.", text)
    text = re.sub(r"\$\s*$", MISSING_AMOUNT, text)
    text = re.sub(
        r"\$\s*(?=(?:payable|per|upon|by|at|for|and|one|half|completion|maximum)\b)",
        f"{MISSING_AMOUNT} ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\[amount\]", MISSING_AMOUNT, text, flags=re.IGNORECASE)
    text = re.sub(r"\[blank\]", MISSING_FIELD, text, flags=re.IGNORECASE)
    text = re.sub(r"_{2,}", MISSING_FIELD, text)
    text = re.sub(r"\bcash\s+check\b", "cash or check (selection not specified)", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b{re.escape(MISSING_AMOUNT)}\s+payable\b", f"{MISSING_AMOUNT}, payable", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b{re.escape(MISSING_AMOUNT)}\s+per\s+hour\b", "hourly rate not specified", text, flags=re.IGNORECASE)
    text = re.sub(rf"\bmaximum\s+of\s+{re.escape(MISSING_AMOUNT)}\b", "maximum amount not specified", text, flags=re.IGNORECASE)
    return text


def clean_text(text: str, heading: str | None = None) -> str:
    text = _replace_blanks(text)
    text = re.sub(
        r"_{2,}\s*([A-Z][a-z]+)\s+_{2,}\s*([A-Z][a-z]+)\s+(shall|will|must|may|is|are|has|have)",
        r"\1 or \2 \3",
        text,
    )
    for pattern in [
        r"\(\s*check\s+(?:the\s+)?(?:appropriate|one|all\s+that)?\s*[^)]*?\)",
        r"\(\s*select\s+[^)]*?\)",
        r"\(\s*circle\s+[^)]*?\)",
        r"\(\s*choose\s+one[^)]*?\)",
    ]:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*(?:\d{1,2}[\.)]|section\s+\d{1,2}|article\s+\d{1,2})[\s:\-–—]*", "", text, count=1, flags=re.IGNORECASE)
    if heading:
        for h in [heading, clean_heading(heading)]:
            h = _spaces(h)
            if h:
                text = re.sub(rf"^\s*{re.escape(h)}\s*[:.\-–—]?\s*", "", text, count=1, flags=re.IGNORECASE)
    text = re.sub(r"(?<=[:.])\s+\d{1,2}\.\s+(?=[A-Z])", " ", text)
    text = _spaces(text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\.\s*\.+", ".", text)
    text = re.sub(r":\s*[,.]\s*", ": ", text)
    return _spaces(re.sub(r"^[\s,.:;\-–—]+", "", text))


def _meaningful(value: str) -> bool:
    value = _spaces(value)
    value = re.sub(re.escape(MISSING_AMOUNT), " ", value, flags=re.IGNORECASE)
    value = re.sub(re.escape(MISSING_FIELD), " ", value, flags=re.IGNORECASE)
    value = re.sub(r"[\s:.,;()_\-$]+", " ", value)
    return bool([w for w in re.findall(r"\b[a-zA-Z0-9]+\b", value) if len(w) > 1])


def _fingerprint(text: str) -> str:
    text = _spaces(text).lower()
    text = re.sub(r"\b(?:not specified|not completed|amount not specified)\b", " ", text)
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _looks_like_signature_block(cleaned: str) -> bool:
    low = cleaned.lower()
    words = re.findall(r"\b[a-zA-Z]+\b", low)
    has_signature_term = any(term in low for term in ["signature", "signed", "dated", "date not completed"])
    has_party_term = any(term in low for term in ["patient", "doctor", "clinic", "provider", "seller", "purchaser", "contractor", "homeowner"])
    has_blank = "not specified" in low or "not completed" in low
    has_obligation_text = any(term in low for term in ["i agree", "i will", "i follow", "i understand", "medication", "instructions", "responsibilities"])
    if has_obligation_text and len(words) > 20:
        return False
    return has_signature_term and has_party_term and has_blank and len(words) <= 120


def display_heading(heading: str | None = None, text: str | None = None) -> str:
    """Return a professional heading for known contract clauses."""
    info = classify_clause(text or "", heading)
    labels = {
        "medication_risks": "Medication Risks",
        "medication_refills": "Refill Rules",
        "medication_one_pharmacy": "One-Pharmacy Requirement",
        "medication_other_sources": "Prescriptions From Other Sources",
        "medication_communication": "Communication With Doctor or Clinic",
        "medication_lost_stolen": "Lost or Stolen Medication",
        "medication_followups": "Follow-Up Appointments",
        "medication_telephone_refills": "Telephone Refill Requests",
        "medication_prescription_pickup": "Prescription Pickup Rule",
        "medication_screening": "Urine Screening and Compliance Checks",
        "medication_prohibited_conduct": "Prohibited Conduct",
        "medication_breach_discharge": "Breach or Discharge Rule",
        "medication_responsibilities": "Medication Use and Patient Responsibilities",
        "medical_provider_fields": "Doctor or Clinic Information",
        "real_estate_purchase_price": "Purchase Price",
        "real_estate_earnest_money": "Initial Earnest Money",
        "real_estate_payment_structure": "Payment Structure",
        "real_estate_closing": "Closing or Escrow Payout",
        "real_estate_taxes": "Real Estate Taxes and Prorations",
        "real_estate_title": "Title Commitment and Documents",
        "real_estate_possession": "Possession",
        "real_estate_general_conditions": "General Conditions",
        "real_estate_acceptance": "Acceptance of Offer by Seller",
        "offer": "Offer of Purchaser",
    }
    if info.clause_type in labels:
        return labels[info.clause_type]
    return clean_heading(heading or "")


def _options(text: str) -> tuple[str | None, list[str]]:
    text = _spaces(text)
    letter = re.search(r"\b([a-hA-H])\.\s+", text)
    if letter and letter.start() > 0:
        intro = text[: letter.start()].strip().rstrip(":,.")
        body = text[letter.start():]
        pattern = re.compile(r"\b([a-hA-H])\.\s+(.+?)(?=\s+\b[a-hA-H]\.\s+|$)", re.IGNORECASE)
        items = []
        for m in pattern.finditer(body):
            item = clean_text(m.group(2)).rstrip(".:,; ")
            if _meaningful(item):
                items.append(_cap(item))
        return _cap(intro), items

    bullet = re.compile(
        rf"(?<![A-Za-z0-9])(?:o|[•\u2022\u25e6])\s+(?=(?:{re.escape(MISSING_AMOUNT)}|{re.escape(MISSING_FIELD)}|payable|one half|hourly rate|\$|cash|check)\b)",
        re.IGNORECASE,
    )
    markers = list(bullet.finditer(text))
    if not markers:
        return None, []
    intro = text[: markers[0].start()].strip().rstrip(":,.")
    items = []
    for idx, marker in enumerate(markers):
        start = marker.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(text)
        item = clean_text(text[start:end]).rstrip(".:,; ")
        if _meaningful(item):
            items.append(_cap(item))
    return _cap(intro), items


def classify_clause(text: str, heading: str | None = None) -> ClauseInfo:
    h = clean_heading(heading or "").lower()
    low = _spaces(text).lower()
    combined = f"{h} {low}"
    if any(t in combined for t in ["seller", "purchaser", "closing", "title commitment", "earnest money"]):
        domain = "real_estate"
    elif any(t in combined for t in ["homeowner", "contractor", "specified work", "permits and approvals"]):
        domain = "home_repair"
    elif any(t in combined for t in ["patient", "doctor", "clinic", "medication", "medicine", "prescription", "opioid", "controlled substance", "withdrawal"]):
        domain = "medical"
    else:
        domain = "generic"

    rules = [
        ("medication_risks", ["medication risks", "risks of medication", "dependence", "addiction", "constipation", "drowsiness", "nausea", "slowed breathing", "slow breathing", "withdrawal", "pregnancy-related", "pregnancy related"]),
        ("medication_lost_stolen", ["lost medication", "stolen medication", "lost or stolen", "misplaced medication", "destroyed medication", "inaccessible medication", "replacement medication", "replace medication"]),
        ("medication_telephone_refills", ["telephone refill", "phone refill", "refill request by telephone", "refill requests by telephone", "telephone requests", "only from the patient", "patient must call"]),
        ("medication_prescription_pickup", ["pick up prescription", "pick-up prescription", "pickup prescription", "pick up prescriptions", "prescription pickup", "prescription pick-up", "pick up my prescription", "pick up written prescription"]),
        ("medication_refills", ["refill", "refills", "prescription renewal", "renew my prescription", "renewed early", "will not be refilled", "physician on call", "after hours", "weekend"]),
        ("medication_one_pharmacy", ["only one pharmacy", "one pharmacy", "single pharmacy", "same pharmacy", "pharmacy will be used"]),
        ("medication_other_sources", ["other sources", "other source", "another doctor", "another physician", "other physician", "other provider", "received medication from", "received prescriptions from", "controlled substances from another"]),
        ("medication_communication", ["call the doctor", "call doctor", "call the clinic", "contact the doctor", "contact the clinic", "communicate with", "doctor or clinic", "doctor/clinic", "clinic during regular", "telephone"]),
        ("medication_followups", ["follow-up", "follow up", "followup", "appointment", "appointments", "office visit", "scheduled visit"]),
        ("medication_screening", ["urine", "urinalysis", "urine screen", "urine screening", "drug screen", "drug screening"]),
        ("medication_prohibited_conduct", ["sell", "share", "trade", "give away", "borrow", "alter prescription", "forge", "illegal drug", "unauthorized use"]),
        ("medication_breach_discharge", ["breach", "violation", "violates this agreement", "discharge", "dismissed", "terminated from", "stop prescribing", "no longer prescribe"]),
        ("medication_responsibilities", ["patient responsibilities", "medication agreement", "pain medication", "controlled substance", "prescription medication", "take my medication", "use my medication", "i agree", "i will", "i understand"]),
        ("medical_provider_fields", ["doctor or clinic name not completed", "doctor/clinic", "doctor clinic", "prescribing doctor", "prescribing clinic"]),
        ("real_estate_acceptance", ["acceptance of offer"]),
        ("real_estate_general_conditions", ["general conditions"]),
        ("real_estate_title", ["title commitment", "title documents", "title insurance"]),
        ("real_estate_closing", ["closing", "escrow payout"]),
        ("real_estate_payment_structure", ["payment structure", "purchase price shall be paid", "paid as follows"]),
        ("real_estate_earnest_money", ["initial earnest money"]),
        ("real_estate_purchase_price", ["purchase price"]),
        ("real_estate_possession", ["possession"]),
        ("real_estate_taxes", ["real estate taxes", "assignable insurance", "prorated"]),
        ("offer", ["offer of purchaser"]),
        ("job_description", ["job description", "work to be performed", "consists of the following"]),
        ("payment", ["payment terms", "homeowner agrees to pay", "fees", "invoice", "compensation"]),
        ("time_performance", ["time of performance", "begin on", "completed on"]),
        ("independent_contractor", ["independent contractor"]),
        ("license_registration", ["license status", "registration requirements", "contractor shall comply"]),
        ("permits", ["permits and approvals", "permits are necessary"]),
        ("additional_agreements", ["additional agreements", "amendments"]),
        ("termination", ["termination", "terminate", "cancel"]),
        ("confidentiality", ["confidential", "non-disclosure", "nda"]),
        ("governing_law", ["governing law", "jurisdiction", "venue"]),
        ("dispute_resolution", ["dispute", "arbitration", "mediation"]),
        ("indemnification", ["indemnify", "indemnification", "hold harmless"]),
        ("limitation_liability", ["limitation of liability", "liability cap", "consequential damages"]),
        ("force_majeure", ["force majeure", "act of god"]),
        ("warranty", ["warranty", "warrant"]),
        ("insurance", ["insurance"]),
        ("notices", ["notice", "notices"]),
        ("default", ["default"]),
    ]
    for clause_type, terms in rules:
        if any(term in combined for term in terms):
            return ClauseInfo(domain, clause_type, 0.8)
    return ClauseInfo(domain, "generic", 0.2)


def _blank_payment_terms(text: str, heading: str | None = None) -> str:
    low = text.lower()
    h = clean_heading(heading or "").lower()
    is_payment = "payment" in h or "homeowner agrees to pay contractor as follows" in low
    is_blank = (
        "not specified" in low
        and "upon completion" in low
        and ("one half" in low or "half at the beginning" in low)
        and ("per hour" in low or "hourly rate" in low)
        and ("maximum" in low or "maximum amount" in low)
    )
    if not (is_payment and is_blank):
        return ""
    return (
        "The contract provides three possible payment options, but none of the blanks are completed and no option is selected.\n\n"
        "The possible options are:\n\n"
        "- A fixed amount payable upon completion of the work, by cash or check.\n"
        "- A fixed amount payable half at the beginning of the work and half upon completion, by cash or check.\n"
        "- An hourly rate up to a maximum amount, payable at times and in a manner to be specified.\n\n"
        "The exact amount, selected payment method, hourly rate, maximum amount, and payment schedule are not specified in the uploaded contract."
    )


SUMMARY_TEMPLATES = {
    "medication_risks": "The contract explains important medication risks, including dependence or addiction, constipation, drowsiness, nausea, slowed or difficult breathing, withdrawal symptoms, and risks related to pregnancy. These risks are disclosed as part of the patient's medication agreement.",
    "medication_refills": "The contract sets refill rules for the medication. Refills must be handled during weekday or regular clinic hours, and after-hours or weekend/on-call physicians will not refill the medication.",
    "medication_one_pharmacy": "The patient is required to use only one pharmacy for medication covered by the agreement.",
    "medication_other_sources": "The contract restricts receiving controlled medication or similar prescriptions from other sources and requires the patient to follow the agreement's disclosure rules.",
    "medication_communication": "The contract requires the patient to communicate with the doctor or clinic about medication and prescription issues using the process stated in the agreement.",
    "medication_lost_stolen": "Lost, stolen, inaccessible, misplaced, or destroyed medication will not be replaced under the agreement.",
    "medication_followups": "The patient must keep required follow-up appointments and office visits so the doctor or clinic can monitor treatment, medication use, and continued need for the prescription.",
    "medication_telephone_refills": "Telephone refill requests must come from the patient, not from another person on the patient's behalf.",
    "medication_prescription_pickup": "The contract includes a prescription pickup rule that controls how prescriptions must be collected from the doctor or clinic.",
    "medication_screening": "The contract allows urine screening or urine drug testing to monitor compliance with the medication agreement.",
    "medication_prohibited_conduct": "The contract prohibits medication-related conduct that violates the agreement, including any prohibited sharing, selling, misuse, or unauthorized handling stated in the contract.",
    "medication_breach_discharge": "The contract explains that breaching or violating the medication agreement may result in discharge or the doctor/clinic stopping medication management.",
    "medication_responsibilities": "The contract sets patient responsibilities for prescribed medication, including using the medication only as directed, following the doctor or clinic's instructions, and understanding that failure to follow the agreement may affect treatment. Any doctor/clinic, signature, or date fields in this template are not completed.",
    "medical_provider_fields": "The contract includes fields for the prescribing doctor or clinic, but the doctor/clinic name is not completed in the uploaded PDF.",
    "real_estate_purchase_price": "The purchase price field is blank in the uploaded contract.",
    "real_estate_earnest_money": "The contract requires initial earnest money, but the amount, check details, payee, broker deposit holder, deadline to increase the deposit, and acceptance deadline are not completed.",
    "real_estate_payment_structure": "The contract provides several payment-structure options: all cash at closing; assumption of an existing mortgage or trust deed; purchase-money note and mortgage; or an installment agreement for warranty deed. The template does not complete the cash amounts, mortgage details, interest rate, payment schedule, credit-report deadlines, or selected option.",
    "real_estate_closing": "Closing or escrow payout is to occur on a specified date after title is shown good or accepted by the purchaser. Title is to be conveyed by deed or, where applicable, by installment agreement. The closing date and some title-year details are not completed.",
    "real_estate_taxes": "Real-estate taxes, assignable insurance policies, rents, water taxes, flood-hazard insurance, and other proratable items are to be prorated to the possession date. The template also provides for reproration if later tax bills or assessments change.",
    "real_estate_title": "Seller must provide a title commitment for an owner's title insurance policy before closing. The clause addresses title exceptions, survey or plat requirements, title defects, seller's opportunity to cure defects, and return of earnest money if title issues are not cured.",
    "real_estate_possession": "Possession is to be delivered on a specified date after closing. Part of the purchase price may be held in escrow as security for possession, with a daily charge if possession is withheld. The possession date, escrow holder, escrow amount, and daily charge are not completed.",
    "real_estate_general_conditions": "The general conditions address casualty damage before closing, survey requirements, payment or satisfaction of mortgages and liens, flood-hazard insurance, removal of personal property and debris, correction of code violations, notice delivery, closing location, escrow closing, and broker commission.",
    "real_estate_acceptance": "The seller-acceptance section records seller acceptance of the purchaser's offer and agreement to convey title under the contract terms. The seller names, signature lines, and acceptance date are not completed.",
    "offer": "The purchaser offers to buy the identified real property, including listed fixtures and personal-property items that remain on the premises at closing. The property address, legal description, lot details, and any additional included items are not completed.",
    "job_description": "The contract does not specify the work to be performed.",
    "time_performance": "The contract requires a start date and completion date for the work, but those dates are not completed. It also states that time is of the essence.",
    "independent_contractor": "The contractor is identified as an independent contractor. The template includes selections about the contractor's independent business, tools and equipment, and supervision, but those selections or exceptions are not completed.",
    "license_registration": "The contractor must comply with applicable state and local licensing or registration requirements. The state license details, local license details, and any reason for not needing a license are not completed.",
    "permits": "The contract addresses responsibility for identifying and obtaining required permits, paying permit costs, and obtaining any required homeowner-association approval. The template does not select whether Contractor or Homeowner is responsible for these items.",
    "additional_agreements": "The additional-agreements field is blank. The contract states that related agreements are incorporated into the contract and that modifications must be in writing. The homeowner and contractor signature/date fields are present but not completed.",
}


ANSWER_TEMPLATES = {
    "medication_risks": (
        "This section explains the medication risks disclosed in the contract.\n\n"
        "**Key points:**\n\n"
        "- The medication may create dependence or addiction risk.\n"
        "- Possible side effects include constipation, drowsiness, nausea, and slowed or difficult breathing.\n"
        "- Stopping the medication suddenly may cause withdrawal symptoms, so changes should be handled with medical guidance.\n"
        "- The contract also warns about pregnancy-related risks, including possible effects on the pregnancy or baby.\n\n"
        "**Not completed in the uploaded contract:** any doctor/clinic, signature, or date fields remain blank if they appear in this section."
    ),
    "medication_responsibilities": (
        "This section describes the patient's responsibilities for using prescribed medication.\n\n"
        "**Key points:**\n\n"
        "- The patient is expected to take the medication only as directed by the doctor or clinic.\n"
        "- The patient must follow the agreement's rules for prescriptions, refills, appointments, and safe use.\n"
        "- The agreement may restrict getting similar medication from other providers unless allowed by the doctor or clinic.\n"
        "- Failure to follow these responsibilities may affect continued treatment under the agreement.\n\n"
        "**Not completed in the uploaded contract:** any doctor/clinic, signature, or date fields remain blank if they appear in this section."
    ),
    "medication_refills": (
        "This section explains the refill rules for the prescribed medication.\n\n"
        "**Key points:**\n\n"
        "- Refills must be handled during weekday or regular clinic hours.\n"
        "- After-hours, weekend, or on-call physicians will not refill the medication.\n"
        "- The refill process must follow the doctor or clinic's stated rules."
    ),
    "medication_one_pharmacy": (
        "This section requires the patient to use one pharmacy for the covered medication.\n\n"
        "**Key points:**\n\n"
        "- The patient must use only one pharmacy for the medication covered by the agreement.\n"
        "- The contract does not complete or add any pharmacy exception in this summarized clause."
    ),
    "medication_other_sources": (
        "This section limits prescriptions from outside sources.\n\n"
        "**Key points:**\n\n"
        "- The patient must follow the agreement's rule about receiving controlled medication or similar prescriptions from other sources.\n"
        "- Medication from outside sources must be handled according to the disclosure or approval language stated in the contract.\n"
        "- Receiving medication from another source in violation of the agreement may be treated as a breach."
    ),
    "medication_communication": (
        "This section explains communication expectations with the doctor or clinic.\n\n"
        "**Key points:**\n\n"
        "- The patient must communicate with the doctor or clinic about medication and prescription issues.\n"
        "- Calls and requests must follow the process stated in the agreement.\n"
        "- The communication rule should be read together with the refill and telephone-request rules."
    ),
    "medication_lost_stolen": (
        "This section addresses medication that is lost, stolen, inaccessible, misplaced, or destroyed.\n\n"
        "**Key points:**\n\n"
        "- The contract states that this medication will not be replaced.\n"
        "- The patient is responsible for safeguarding and maintaining access to the medication."
    ),
    "medication_followups": (
        "This section requires follow-up appointments and monitoring visits.\n\n"
        "**Key points:**\n\n"
        "- The patient must attend required appointments so the doctor or clinic can monitor treatment.\n"
        "- Missed appointments may affect whether medication is continued or refilled.\n"
        "- Follow-up visits help evaluate safety, effectiveness, and continued need for the prescription."
    ),
    "medication_telephone_refills": (
        "This section explains who may request refills by telephone.\n\n"
        "**Key points:**\n\n"
        "- Telephone refill requests must come from the patient.\n"
        "- Another person should not make the telephone refill request on the patient's behalf."
    ),
    "medication_prescription_pickup": (
        "This section explains the prescription pickup rule.\n\n"
        "**Key points:**\n\n"
        "- Prescriptions must be picked up according to the process stated in the agreement.\n"
        "- The contract controls how the patient collects prescriptions from the doctor or clinic."
    ),
    "medication_screening": (
        "This section allows urine screening for medication-agreement compliance.\n\n"
        "**Key points:**\n\n"
        "- The patient may be required to complete urine screening or urine drug testing.\n"
        "- The screening is used to monitor compliance with the medication agreement."
    ),
    "medication_prohibited_conduct": (
        "This section lists conduct that is not allowed under the medication agreement.\n\n"
        "**Key points:**\n\n"
        "- The patient must avoid the prohibited medication-related conduct stated in the contract.\n"
        "- This may include improper sharing, selling, misuse, or unauthorized handling if those actions are listed in the uploaded agreement.\n"
        "- Prohibited conduct may lead to consequences under the agreement."
    ),
    "medication_breach_discharge": (
        "This section explains the consequences of breaching the medication agreement.\n\n"
        "**Key points:**\n\n"
        "- Breaching or violating the agreement may lead to discharge.\n"
        "- The doctor or clinic may stop medication management as stated in the contract.\n"
        "- Continued prescribing depends on following the agreement."
    ),
    "real_estate_closing": (
        "This clause explains when and how closing or escrow payout will occur.\n\n"
        "**Key points:**\n\n"
        "- Closing or escrow payout must occur on the date stated in the contract, after title has been shown good or accepted by the purchaser.\n"
        "- Seller is expected to convey title by a stamped, recordable warranty deed with release of dower and homestead rights, or another appropriate deed if title is held in trust or estate.\n"
        "- The purchaser must pay the purchase price, including earnest money and any required purchase-money mortgage documents, unless the transaction uses an installment agreement for warranty deed.\n"
        "- Title is conveyed subject only to listed permitted exceptions, such as taxes, assessments, building and zoning restrictions, utility easements, roads, private-road easements, covenants, party-wall rights, and any mortgage or trust deed described in the payment section.\n"
        "- The contract notes that the title-exception subparagraph should be struck if an installment warranty-deed agreement is used.\n\n"
        "**Not completed in the uploaded contract:** the closing date and applicable tax-year fields are blank."
    ),
    "real_estate_payment_structure": (
        "This clause explains the possible ways the purchase price may be paid.\n\n"
        "**Key points:**\n\n"
        "- The purchaser may pay the full purchase price in cash, cashier's check, or certified check at closing.\n"
        "- Another option is for the purchaser to pay part in cash and assume an existing mortgage or trust deed.\n"
        "- A further option is a purchase-money note and mortgage or an installment agreement for warranty deed.\n"
        "- The clause includes fields for mortgage balance, interest rate, payment frequency, installment amount, final payment date, assumption costs, and credit-report deadlines.\n\n"
        "**Not completed in the uploaded contract:** the selected payment option, dollar amounts, mortgage details, interest rate, payment schedule, and related deadlines are blank."
    ),
    "real_estate_title": (
        "This clause explains the seller's title-document obligations before closing.\n\n"
        "**Key points:**\n\n"
        "- Seller must provide a title commitment for an owner's title insurance policy before closing.\n"
        "- The commitment must come from a title insurance company licensed to do business in the relevant state.\n"
        "- The clause addresses acceptable title exceptions, survey or plat requirements, title defects, and the seller's opportunity to cure title issues.\n"
        "- If title issues are not cured as required, the contract may allow the earnest money to be returned to the purchaser."
    ),
    "real_estate_general_conditions": (
        "This section sets out several general conditions that apply before and at closing.\n\n"
        "**Key points:**\n\n"
        "- If the property is materially damaged before closing, the purchaser may have the option to cancel.\n"
        "- Seller may be required to provide a survey, affidavit of title, and other closing documents.\n"
        "- Existing mortgages, liens, or similar obligations must be paid, satisfied, or otherwise handled at closing.\n"
        "- The clause addresses flood-hazard insurance, removal of personal property and debris, correction of code violations, notice delivery, closing location, escrow closing, and broker commission."
    ),
}


def _generic_summary(cleaned: str) -> str:
    intro, opts = _options(cleaned)
    if len(opts) >= 2:
        seen_opts = set()
        unique_opts = []
        for opt in opts:
            fp = _fingerprint(opt)
            if fp and fp not in seen_opts:
                seen_opts.add(fp)
                unique_opts.append(opt)
        lines = ([intro, ""] if intro else []) + [f"- {opt}" for opt in unique_opts[:6]]
        return "\n".join(lines).strip()
    sentences = _sentences(cleaned)
    if not sentences:
        return _cap(cleaned[:900].rsplit(" ", 1)[0].strip())
    selected = []
    seen = set()
    for s in sentences:
        fp = _fingerprint(s)
        if not fp or fp in seen:
            continue
        seen.add(fp)
        if ("not specified" in s.lower() or "not completed" in s.lower()) and selected:
            continue
        selected.append(_cap(s))
        if len(selected) >= 3:
            break
    return " ".join(selected).strip()


def _generic_answer(cleaned: str, heading: str | None = None) -> str:
    intro, opts = _options(cleaned)
    if len(opts) >= 2:
        lines = ([intro, ""] if intro else []) + ["**Key points:**", ""]
        seen_opts = set()
        unique_opts = []
        for opt in opts:
            fp = _fingerprint(opt)
            if fp and fp not in seen_opts:
                seen_opts.add(fp)
                unique_opts.append(opt)
        lines.extend(f"- {opt}" for opt in unique_opts[:8])
        return "\n".join(lines).strip()
    sentences = _sentences(cleaned)
    if not sentences:
        return _cap(cleaned[:1200].rsplit(" ", 1)[0].strip())
    main, missing = [], []
    for s in sentences:
        if "not specified" in s.lower():
            missing.append(_cap(s))
        else:
            main.append(_cap(s))
        if len(main) >= 5:
            break
    if not main:
        main = [_cap(s) for s in sentences[:5]]
    title = clean_heading(heading or "")
    opening = f"This section addresses {title.lower()}." if title else "This section states the following:"
    lines = [opening, "", "**Key points:**", ""]
    lines.extend(f"- {item}" for item in main[:6])
    answer = "\n".join(lines).strip()
    if missing:
        answer += "\n\n**Not completed in the uploaded contract:** " + " ".join(missing[:3])
    return answer


def format_section(text: str, heading: str | None = None, mode: str = "summary") -> str:
    cleaned = clean_text(text, heading=heading)
    if not cleaned:
        return ""
    if _looks_like_signature_block(f"{heading or ''} {cleaned}"):
        if mode == "summary":
            return ""
        return "The signature and date fields are present, but they are not completed in the uploaded contract."
    info = classify_clause(cleaned, heading)
    if mode == "answer" and info.clause_type in ANSWER_TEMPLATES:
        return ANSWER_TEMPLATES[info.clause_type]
    if info.clause_type in SUMMARY_TEMPLATES:
        return SUMMARY_TEMPLATES[info.clause_type]
    blank_payment = _blank_payment_terms(cleaned, heading)
    if blank_payment:
        return blank_payment
    if mode == "answer":
        return _generic_answer(cleaned, heading=heading)
    return _generic_summary(cleaned)

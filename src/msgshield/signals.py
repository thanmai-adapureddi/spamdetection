"""Rule-based heuristic risk signal detectors for SMS spam explainability."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SignalSpec:
    """Static definition of a risk signal used for detection and documentation."""

    signal_id: str
    label: str
    severity: str  # "high" | "medium" | "low"
    weight: float
    description: str
    why_it_matters: str
    example: str


@dataclass(frozen=True)
class SignalDetection:
    """Concrete detection result for a single signal on a message."""

    signal_id: str
    label: str
    severity: str
    weight: float
    matches: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    description: str


SIGNAL_CATALOG: tuple[SignalSpec, ...] = (
    SignalSpec(
        signal_id="url_link",
        label="Embedded URL / Shortener",
        severity="high",
        weight=0.26,
        description="Contains a web link, suspicious domain, or shortened URL.",
        why_it_matters="Phishing campaigns use links—especially shorteners—to hide fake login or malware pages.",
        example="Claim your refund at bit.ly/verify-now",
    ),
    SignalSpec(
        signal_id="credential_request",
        label="Account / Credential Cue",
        severity="high",
        weight=0.24,
        description="References sensitive account actions, OTPs, passwords, or banking security.",
        why_it_matters="Attackers impersonate banks or couriers to trick recipients into sharing login or card details.",
        example="Your bank account is suspended. Verify your PIN.",
    ),
    SignalSpec(
        signal_id="phone_shortcode",
        label="Phone Number / Shortcode",
        severity="medium",
        weight=0.18,
        description="Includes a phone number or SMS shortcode commonly used for callbacks or premium billing.",
        why_it_matters="Smishing messages often route victims to premium-rate numbers or social-engineering call centers.",
        example="Call 0800-123-4567 or text WIN to 87121.",
    ),
    SignalSpec(
        signal_id="currency_prize",
        label="Money / Prize Bait",
        severity="medium",
        weight=0.18,
        description="Mentions cash amounts, currency symbols, vouchers, or prize claims.",
        why_it_matters="Financial windfalls and free gift cards are the most common lure in promotional SMS spam.",
        example="You WON a £1,000 gift voucher!",
    ),
    SignalSpec(
        signal_id="urgency_pressure",
        label="Urgency / Pressure Cue",
        severity="medium",
        weight=0.16,
        description="Uses time pressure or threatening deadlines to force immediate action.",
        why_it_matters="Urgency short-circuits skepticism and pushes people to tap links before verifying the sender.",
        example="FINAL NOTICE: Act now within 24 hours.",
    ),
    SignalSpec(
        signal_id="call_to_action",
        label="Action Prompt / Opt-Out",
        severity="low",
        weight=0.10,
        description="Prompts the recipient to click, reply, claim, redeem, or reply STOP.",
        why_it_matters="Bulk spam templates typically pair a lure with an immediate action verb or STOP footer.",
        example="Reply YES to claim or STOP to opt out.",
    ),
    SignalSpec(
        signal_id="obfuscation",
        label="Character Obfuscation",
        severity="medium",
        weight=0.14,
        description="Uses leetspeak substitutions or symbol swaps to evade simple keyword filters.",
        why_it_matters="Spammers replace letters with digits or symbols (e.g., fr33, c@sh) to bypass naive blocklists.",
        example="Fr33 c@sh prize—cl!ck now",
    ),
    SignalSpec(
        signal_id="excessive_caps",
        label="Excessive Capitalization",
        severity="low",
        weight=0.08,
        description="Heavy use of ALL-CAPS words to grab attention.",
        why_it_matters="Aggressive capitalization is common in urgent scam alerts and promotional blasts.",
        example="URGENT FREE ENTRY WINNER TODAY",
    ),
    SignalSpec(
        signal_id="excessive_punctuation",
        label="Repeated Punctuation",
        severity="low",
        weight=0.06,
        description="Contains repeated exclamation or question marks (e.g., !! or !?).",
        why_it_matters="Multiple exclamation marks amplify false excitement or panic.",
        example="Congratulations!!! Claim now!!",
    ),
)

_SPEC_BY_ID: dict[str, SignalSpec] = {spec.signal_id: spec for spec in SIGNAL_CATALOG}

_PATTERNS: dict[str, re.Pattern[str]] = {
    "url_link": re.compile(
        r"(?i)\b(?:https?://\S+|www\.\S+|(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly|rb\.gy|is\.gd|shorturl\.at|cutt\.ly)/\S+|"
        r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|info|biz|xyz|top|vip|club|click|link|online|site|co\.uk|uk|io)\b(?:/\S*)?)"
    ),
    "credential_request": re.compile(
        r"(?i)\b(?:verify(?:\s+your)?|password|passcode|pin\s*(?:code|number)?|otp|cvv|ssn|"
        r"bank\s+account|account\s+(?:suspended|locked|frozen|blocked|limited)|"
        r"security\s+alert|unusual\s+activity|login|log\s+in|update\s+(?:your\s+)?(?:details|billing|info|payment)|"
        r"confirm\s+your)\b"
    ),
    "phone_shortcode": re.compile(
        r"(?i)(?:\+?\d[\d\s().-]{7,}\d\b|\b(?:text|txt|reply|send|call)\s+(?:[a-z]{1,10}\s+)?to\s+\d{4,6}\b|\b08\d{7,9}\b)"
    ),
    "currency_prize": re.compile(
        r"(?i)(?:[£$€₹]\s?\d[\d,.]*(?:k|m)?\b|\b\d[\d,.]*\s?(?:gbp|usd|eur|inr|pounds?|dollars?|euros?)\b|"
        r"\b(?:won|winner|prize|jackpot|cash\s+bonus|free\s+cash|gift\s+card|voucher|reward|guaranteed\s+cash|lottery)\b)"
    ),
    "urgency_pressure": re.compile(
        r"(?i)\b(?:urgent|immediately|act\s+now|limited\s+time|expires?(?:\s+soon|\s+today)?|"
        r"final\s+notice|last\s+chance|24\s*hours?|48\s*hours?|today\s+only|asap|right\s+now|"
        r"before\s+it'?s\s+too\s+late|hurry|don'?t\s+miss|immediate\s+action)\b"
    ),
    "call_to_action": re.compile(
        r"(?i)\b(?:click\s+here|tap\s+here|claim\s+(?:now|your|free|it)|redeem|reply\s+(?:yes|now|win|claim|stop)|"
        r"text\s+(?:back|now|yes|win|stop)|call\s+now|opt\s*out|to\s+unsubscribe|std\s+txt\s+rate|t&c'?s?\s+apply)\b"
    ),
    "obfuscation": re.compile(
        r"(?i)\b(?:fr[3e][3e]|c[@4]sh|cl[!1]ck|w[!1]n(?:n[3e]r)?|pr[!1]z[3e]|v[3e]r[!1]fy|f[r]33|fr££|@ccount|p[@4]yment)\b"
    ),
    "excessive_punctuation": re.compile(r"[!?]{2,}"),
}


def _collect_regex_matches(
    signal_id: str,
    text: str,
) -> SignalDetection | None:
    pattern = _PATTERNS[signal_id]
    found = list(pattern.finditer(text))
    if not found:
        return None
    spec = _SPEC_BY_ID[signal_id]
    matches = tuple(dict.fromkeys(m.group(0).strip() for m in found if m.group(0).strip()))
    spans = tuple((m.start(), m.end()) for m in found)
    return SignalDetection(
        signal_id=spec.signal_id,
        label=spec.label,
        severity=spec.severity,
        weight=spec.weight,
        matches=matches,
        spans=spans,
        description=spec.description,
    )


def _detect_excessive_caps(text: str) -> SignalDetection | None:
    words = [w for w in re.findall(r"[A-Za-z]{2,}", text)]
    caps_words = [w for w in words if w.isupper()]
    letters = [ch for ch in text if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0

    if len(letters) >= 12 and (upper_ratio >= 0.40 or len(caps_words) >= 3):
        spec = _SPEC_BY_ID["excessive_caps"]
        spans = tuple(
            (m.start(), m.end())
            for m in re.finditer(r"\b[A-Z]{2,}\b", text)
        )
        matches = tuple(dict.fromkeys(caps_words[:8]))
        return SignalDetection(
            signal_id=spec.signal_id,
            label=spec.label,
            severity=spec.severity,
            weight=spec.weight,
            matches=matches,
            spans=spans,
            description=spec.description,
        )
    return None


def detect_risk_signals(text: str) -> list[SignalDetection]:
    """Run all heuristic risk detectors against a message and return matches ordered by severity."""
    if not text or not text.strip():
        return []

    detections: list[SignalDetection] = []
    for signal_id in (
        "url_link",
        "credential_request",
        "phone_shortcode",
        "currency_prize",
        "urgency_pressure",
        "obfuscation",
        "call_to_action",
        "excessive_punctuation",
    ):
        result = _collect_regex_matches(signal_id, text)
        if result is not None:
            detections.append(result)

    caps_result = _detect_excessive_caps(text)
    if caps_result is not None:
        detections.append(caps_result)

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    detections.sort(key=lambda d: (severity_rank.get(d.severity, 3), -d.weight))
    return detections


def compute_signal_score(detections: list[SignalDetection]) -> float:
    """Combine matched signal weights into a bounded [0, 1] heuristic risk score."""
    if not detections:
        return 0.0
    total = sum(d.weight for d in detections)
    return round(min(1.0, total), 4)


def signal_catalog_as_dicts() -> list[dict[str, Any]]:
    """Return the signal catalog formatted for UI tables."""
    return [
        {
            "Signal": s.label,
            "ID": s.signal_id,
            "Severity": s.severity.upper(),
            "Weight": s.weight,
            "Description": s.description,
            "Why It Matters": s.why_it_matters,
            "Example": s.example,
        }
        for s in SIGNAL_CATALOG
    ]

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

from .retrieval import Evidence, format_evidence, retrieve_evidence
from .llm_client import get_llm_client

logger = logging.getLogger(__name__)


KEYBOARD_PATTERNS = [
    "qwerty", "asdfgh", "zxcvbn", "qazwsx"
]


def validate_claim_input(claim: str) -> Tuple[bool, str]:
    if not isinstance(claim, str):
        return False, "Claim must be a string."
    if not claim or not claim.strip():
        return False, "Please enter a news claim to verify."
    text = claim.strip()
    if re.search(r'(.)\1{4,}', text):
        return False, "Claim appears to contain repeated characters. Please enter a meaningful claim."
    text_lower = text.lower()
    for pattern in KEYBOARD_PATTERNS:
        if pattern in text_lower:
            return False, "Claim appears to be a keyboard pattern. Please enter a meaningful news claim."
    return True, ""


class Verdict(str, Enum):
    TRUE = "True"
    FALSE = "False"
    MISLEADING = "Misleading"
    UNVERIFIED = "Unverified"


class EvidenceRelation(str, Enum):
    SUPPORTING = "Supporting"
    CONTRADICTING = "Contradicting"
    RELATED = "Related / Relationship unclear"


@dataclass
class ClassifiedEvidence:
    evidence: Evidence
    relation: EvidenceRelation
    reasoning: str = ""
    def to_dict(self) -> dict:
        return {"evidence": self.evidence.to_dict(), "relation": self.relation.value, "reasoning": self.reasoning}


@dataclass
class VerificationResult:
    claim: str
    verdict: Verdict
    confidence: float
    evidence: List[Evidence] = field(default_factory=list)
    supporting_evidence: List[ClassifiedEvidence] = field(default_factory=list)
    contradicting_evidence: List[ClassifiedEvidence] = field(default_factory=list)
    related_evidence: List[ClassifiedEvidence] = field(default_factory=list)
    explanation: str = ""
    limitations: str = ""
    mock_mode: bool = False
    input_valid: bool = True
    error: str = ""
    def to_dict(self) -> dict:
        return {
            "claim": self.claim, "verdict": self.verdict.value, "confidence": round(self.confidence, 4),
            "evidence": [e.to_dict() for e in self.evidence],
            "supporting_evidence": [e.to_dict() for e in self.supporting_evidence],
            "contradicting_evidence": [e.to_dict() for e in self.contradicting_evidence],
            "related_evidence": [e.to_dict() for e in self.related_evidence],
            "explanation": self.explanation, "limitations": self.limitations,
            "mock_mode": self.mock_mode, "input_valid": self.input_valid, "error": self.error,
        }

SYSTEM_PROMPT = """You are a fact-checking assistant. Your task is to evaluate claims against retrieved evidence from BBC News RSS summaries.

VERDICT CATEGORIES:
- True: The claim is directly supported by the evidence.
- False: The claim is directly contradicted by the evidence.
- Misleading: The claim contains elements of truth but is presented in a way that distorts the overall picture, omits critical context, or exaggerates.
- Unverified: The evidence is insufficient, contradictory, or missing to determine truthfulness.

RULES:
1. Base your verdict ONLY on the provided evidence. Do not use external knowledge.
2. If evidence is missing, weak, or contradictory, return Unverified.
3. Clearly distinguish between RSS summaries and full article content.
4. Note that BBC RSS summaries may not contain complete information.
5. Provide a concise explanation citing specific evidence.
6. Include limitations of the available evidence.

Format your response as:
VERDICT: [True/False/Misleading/Unverified]
CONFIDENCE: [0.0-1.0]
EXPLANATION: [your reasoning]
LIMITATIONS: [evidence limitations]"""

EVIDENCE_CLASSIFICATION_PROMPT = """You are an evidence analysis assistant. Your task is to classify the relationship between a claim and each piece of evidence.

For each piece of evidence, determine if it:
- SUPPORTING: The evidence directly supports or confirms the claim.
- CONTRADICTING: The evidence directly contradicts or refutes the claim.
- RELATED / RELATIONSHIP UNCLEAR: The evidence is topically related but does not clearly support or contradict the claim, or the relationship is ambiguous.

IMPORTANT RULES:
1. Do NOT use similarity scores to determine relationship. Similarity indicates topical relevance, NOT truth.
2. Do NOT use simple keyword matching (e.g., presence of "not") to determine contradiction.
3. Analyze the actual semantic meaning of the evidence relative to the claim.
4. If the relationship cannot be reliably established, classify as "RELATED / Relationship unclear".
5. Base classification ONLY on the provided evidence text and claim.

Format your response for each evidence item as:
EVIDENCE [index]:
RELATION: [Supporting/Contradicting/Related / Relationship unclear]
REASONING: [brief justification]

---"""

def parse_llm_response(response: str) -> tuple:
    verdict = Verdict.UNVERIFIED; confidence = 0.0; explanation = ""; limitations = ""
    lines = response.strip().split("\n")
    current_field = None
    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith("VERDICT:"):
            v = stripped.split(":", 1)[1].strip()
            try: verdict = Verdict(v)
            except ValueError:
                try: verdict = Verdict(v.capitalize())
                except ValueError:
                    v_lower = v.lower()
                    if v_lower == "true": verdict = Verdict.TRUE
                    elif v_lower == "false": verdict = Verdict.FALSE
                    elif v_lower == "misleading": verdict = Verdict.MISLEADING
                    elif v_lower == "unverified": verdict = Verdict.UNVERIFIED
                    else: verdict = Verdict.UNVERIFIED
            current_field = None
        elif upper.startswith("CONFIDENCE:"):
            try: confidence = float(stripped.split(":", 1)[1].strip()); confidence = max(0.0, min(1.0, confidence))
            except ValueError: confidence = 0.0
            current_field = None
        elif upper.startswith("EXPLANATION:"):
            explanation = stripped.split(":", 1)[1].strip()
            current_field = "explanation"
        elif upper.startswith("LIMITATIONS:"):
            limitations = stripped.split(":", 1)[1].strip()
            current_field = "limitations"
        elif current_field == "explanation" and stripped:
            explanation += " " + stripped
        elif current_field == "limitations" and stripped:
            limitations += " " + stripped
    if not explanation: explanation = response.strip()
    return verdict, confidence, explanation, limitations

def parse_evidence_classification(response: str, evidence_list: List[Evidence]) -> List[ClassifiedEvidence]:
    n = len(evidence_list); parsed = {}; current_index = -1; current_relation = None; current_reasoning = ""
    lines = response.strip().split("\n")
    for line in lines:
        line = line.strip()
        if line.upper().startswith("EVIDENCE [") and "]" in line:
            if 0 <= current_index < n and current_index not in parsed:
                relation_text = (current_relation or "").strip().casefold()
                if relation_text == "supporting":
                    relation = EvidenceRelation.SUPPORTING
                elif relation_text == "contradicting":
                    relation = EvidenceRelation.CONTRADICTING
                else:
                    relation = EvidenceRelation.RELATED
                parsed[current_index] = ClassifiedEvidence(evidence=evidence_list[current_index], relation=relation, reasoning=current_reasoning.strip())
            try: current_index = int(line.split("[")[1].split("]")[0]) - 1; current_relation = None; current_reasoning = ""
            except (IndexError, ValueError): current_index = -1
        elif line.upper().startswith("RELATION:"): current_relation = line.split(":", 1)[1].strip()
        elif line.upper().startswith("REASONING:"): current_reasoning = line.split(":", 1)[1].strip()
    if 0 <= current_index < n and current_index not in parsed:
        relation_text = (current_relation or "").strip().casefold()
        if relation_text == "supporting":
            relation = EvidenceRelation.SUPPORTING
        elif relation_text == "contradicting":
            relation = EvidenceRelation.CONTRADICTING
        else:
            relation = EvidenceRelation.RELATED
        parsed[current_index] = ClassifiedEvidence(evidence=evidence_list[current_index], relation=relation, reasoning=current_reasoning.strip())
    classified = []
    for i, ev in enumerate(evidence_list):
        if i in parsed: classified.append(parsed[i])
        else: classified.append(ClassifiedEvidence(evidence=evidence_list[i], relation=EvidenceRelation.RELATED, reasoning="LLM classification missing, defaulting to Related"))
    return classified

def classify_evidence(claim: str, evidence: List[Evidence], force_mock: bool = False) -> List[ClassifiedEvidence]:
    if not evidence: return []
    evidence_text = ""
    for i, ev in enumerate(evidence, 1):
        evidence_text += f"\nEVIDENCE [{i}]:\nTitle: {ev.title}\nSummary: {ev.description}\nURL: {ev.url}\nPublished: {ev.published_at}\n"
    prompt = f"{EVIDENCE_CLASSIFICATION_PROMPT}\n\nClaim: {claim}\n{evidence_text}\n\nClassify each evidence item:"
    try: llm = get_llm_client(force_mock=force_mock)
    except Exception as e: logger.error("LLM client initialization failed: %s", e); raise RuntimeError(f"LLM client unavailable: {e}")
    try:
        response = llm.generate(prompt, system_prompt="", temperature=0.1)
        return parse_evidence_classification(response, evidence)
    except RuntimeError as e: logger.error("LLM unavailable for evidence classification: %s", e); raise
    except Exception as e: logger.error("Evidence classification failed: %s", e); raise

def verify_claim(claim: str, k: int = 5, threshold: float = 0.7, force_mock: bool = False) -> VerificationResult:
    is_valid, error_msg = validate_claim_input(claim)
    if not is_valid:
        return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, explanation=error_msg, limitations="", mock_mode=force_mock, input_valid=False, error=error_msg)
    from core.nlp.preprocessing import preprocess_claim
    processed = preprocess_claim(claim)
    evidence = retrieve_evidence(processed.processed_text, k=k, threshold=threshold)
    if not evidence:
        return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, evidence=[], explanation="No relevant evidence found in the BBC News corpus for this claim.", limitations="The BBC News RSS corpus may not cover this topic, or the claim uses terminology not present in the summaries.", mock_mode=force_mock)
    try: classified = classify_evidence(claim, evidence, force_mock=force_mock)
    except RuntimeError as e:
        return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, evidence=evidence, explanation="", limitations=f"Evidence classification service unavailable: {e}", mock_mode=force_mock, input_valid=True, error=f"Evidence classification service unavailable: {e}")
    supporting = [c for c in classified if c.relation == EvidenceRelation.SUPPORTING]
    contradicting = [c for c in classified if c.relation == EvidenceRelation.CONTRADICTING]
    related = [c for c in classified if c.relation == EvidenceRelation.RELATED]
    if not supporting and not contradicting:
        return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, evidence=evidence, supporting_evidence=supporting, contradicting_evidence=contradicting, related_evidence=related, explanation="Evidence found but none clearly supports or contradicts the claim.", limitations="Evidence is topically related but relationship to claim is unclear.", mock_mode=force_mock)
    if supporting and contradicting:
        return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, evidence=evidence, supporting_evidence=supporting, contradicting_evidence=contradicting, related_evidence=related, explanation="Evidence both supports and contradicts the claim; cannot determine truthfulness.", limitations="Contradictory evidence found; claim cannot be verified as True or False.", mock_mode=force_mock)
    evidence_text = format_evidence(evidence)
    prompt = f"{evidence_text}\n\nClaim: {claim}\n\nEvaluate this claim based ONLY on the evidence above."
    try: llm = get_llm_client(force_mock=force_mock)
    except Exception as e: logger.error("LLM client initialization failed: %s", e); return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, evidence=evidence, supporting_evidence=supporting, contradicting_evidence=contradicting, related_evidence=related, explanation="", limitations=f"Verification service unavailable: {e}", mock_mode=force_mock, input_valid=True, error=f"Verification service unavailable: {e}")
    try:
        response = llm.generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.1)
        verdict, confidence, explanation, limitations = parse_llm_response(response)
        if verdict == Verdict.UNVERIFIED and confidence < 0.3: confidence = 0.1
    except RuntimeError as e:
        logger.error("LLM unavailable: %s", e)
        return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, evidence=evidence, supporting_evidence=supporting, contradicting_evidence=contradicting, related_evidence=related, explanation="", limitations=f"Verification service unavailable: {e}", mock_mode=force_mock, input_valid=True, error=f"Verification service unavailable: {e}")
    except Exception as e:
        logger.error("LLM generation failed: %s", e)
        return VerificationResult(claim=claim, verdict=Verdict.UNVERIFIED, confidence=0.0, evidence=evidence, supporting_evidence=supporting, contradicting_evidence=contradicting, related_evidence=related, explanation=f"Verification failed due to technical error: {e}", limitations="Could not complete verification due to technical error.", mock_mode=force_mock)
    if verdict != Verdict.UNVERIFIED and not evidence:
        verdict = Verdict.UNVERIFIED; confidence = 0.0; explanation = "Verdict requires supporting evidence; none found."
    return VerificationResult(claim=claim, verdict=verdict, confidence=confidence, evidence=evidence, supporting_evidence=supporting, contradicting_evidence=contradicting, related_evidence=related, explanation=explanation, limitations=limitations, mock_mode=force_mock)

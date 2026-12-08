import json
import logging
from django.http import JsonResponse
from django.shortcuts import render
from django.views import View
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator

from rag_engine.services.verification import verify_claim, VerificationResult
from rag_engine.services.retrieval import Evidence

logger = logging.getLogger(__name__)


@method_decorator(csrf_exempt, name='dispatch')
class VerifyClaimView(View):
    """API endpoint for claim verification."""

    def post(self, request):
        """Verify a news claim.

        Expected JSON body:
        {
            "claim": "string",
            "k": int (optional, default 5),
            "threshold": float (optional, default 0.7)
        }

        Returns:
        {
            "original_claim": "string",
            "processed_claim": "string",
            "verdict": "True|False|Misleading|Unverified",
            "explanation": "string",
            "confidence": float or null,
            "supporting_evidence": [...],
            "contradicting_evidence": [...],
            "related_evidence": [...],
            "sources": [...],
            "verification_status": "completed|no_evidence|error",
            "mock_mode": boolean,
            "error": "string or null"
        }
        """
        try:
            data = json.loads(request.body.decode('utf-8', errors='replace'))
        except json.JSONDecodeError:
            return JsonResponse({
                "original_claim": "",
                "processed_claim": "",
                "verdict": "Unverified",
                "explanation": "",
                "confidence": None,
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "related_evidence": [],
                "sources": [],
                "verification_status": "error",
                "mock_mode": False,
                "error": "Invalid JSON body"
            }, status=400)

        claim = data.get("claim", "").strip()
        k = data.get("k", 5)
        threshold = data.get("threshold", 0.7)

        if not claim:
            return JsonResponse({
                "original_claim": "",
                "processed_claim": "",
                "verdict": "Unverified",
                "explanation": "Empty claim provided.",
                "confidence": None,
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "related_evidence": [],
                "sources": [],
                "verification_status": "error",
                "mock_mode": False,
                "error": "Claim text is required"
            }, status=400)

        # Use force_mock for testing/demo purposes when NVIDIA API key is not configured
        # In production, this would be False and require valid NVIDIA_API_KEY
        from django.conf import settings
        force_mock = getattr(settings, 'NVIDIA_API_KEY', None) in (None, "your-nvidia-api-key-here")

        try:
            # Use NLP preprocessing
            from core.nlp.preprocessing import preprocess_claim
            processed = preprocess_claim(claim)

            # Verify claim
            result = verify_claim(
                claim=claim,
                k=k,
                threshold=threshold,
                force_mock=force_mock
            )

            # Format response
            all_classified = result.supporting_evidence + result.contradicting_evidence + result.related_evidence
            response = {
                "original_claim": result.claim,
                "processed_claim": processed.processed_text,
                "verdict": result.verdict.value,
                "explanation": result.explanation,
                "confidence": round(result.confidence, 4) if result.confidence > 0 else None,
                "supporting_evidence": [e.to_dict() for e in result.supporting_evidence],
                "contradicting_evidence": [e.to_dict() for e in result.contradicting_evidence],
                "related_evidence": [e.to_dict() for e in result.related_evidence],
                "sources": [e.to_dict() for e in (result.supporting_evidence + result.contradicting_evidence + result.related_evidence)],
                "verification_status": "completed" if result.verdict.value != "Unverified" else "no_evidence",
                "mock_mode": result.mock_mode,
                "error": None
            }

            return JsonResponse(response)

        except Exception as e:
            logger.error("Verification failed: %s", e)
            return JsonResponse({
                "original_claim": claim,
                "processed_claim": "",
                "verdict": "Unverified",
                "explanation": "",
                "confidence": None,
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "related_evidence": [],
                "sources": [],
                "verification_status": "error",
                "mock_mode": False,
                "error": f"Verification failed: {str(e)}"
            }, status=500)


def index(request):
    """Main page view."""
    return render(request, 'index.html')

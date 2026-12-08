"""Manual smoke script for claim input validation."""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "truthlens.settings")

import django  # noqa: E402

django.setup()

from rag_engine.services.verification import validate_claim_input  # noqa: E402


def main() -> None:
    samples = [
        "",
        "   ",
        "asdfghjkl",
        "qwerty123",
        "!!!!!!",
        "Test claim",
        "Breaking news today",
        "Prime Minister announced new policy",
        "Stock market crashed 5% today",
    ]
    print("Testing validate_claim_input:")
    for claim in samples:
        is_valid, error = validate_claim_input(claim)
        print(f'  "{claim}" -> valid={is_valid} error="{error}"')


if __name__ == "__main__":
    main()

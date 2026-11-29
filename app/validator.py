cat << 'EOF' > app/validator.py
from typing import List, Dict, Any
from app.schemas import AnswerPayload

def validate_evidence(
    draft_text: str,
    claimed_source: str,
    retrieved_notes: List[Dict[str, Any]],
) -> AnswerPayload:
    valid_ids = {note["id"] for note in retrieved_notes}
    if not claimed_source or claimed_source not in valid_ids:
        return AnswerPayload(
            text="I could not find a verified support note answering your question.",
            source="none",
        )
    return AnswerPayload(text=draft_text.strip(), source=claimed_source)
EOF

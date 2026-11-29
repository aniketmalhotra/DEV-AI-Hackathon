cat << 'EOF' > app/hidevs_adapter.py
import json
import uuid
from typing import Any, Dict, List
from app.schemas import SupportNote
from app.vector_store import retriever
from app.agent import agent_graph


def _parse_notes(raw_notes: Any) -> List[SupportNote]:
    if isinstance(raw_notes, str):
        raw_notes = json.loads(raw_notes)
    if not isinstance(raw_notes, list) or len(raw_notes) == 0:
        raise ValueError("notes must be a non-empty list or JSON string")

    parsed: List[SupportNote] = []
    for idx, item in enumerate(raw_notes):
        if isinstance(item, dict) and str(item.get("content", "")).strip():
            parsed.append(
                SupportNote(
                    id=str(item.get("id") or f"NOTE-{idx + 1}").strip(),
                    content=str(item["content"]).strip(),
                )
            )
        elif isinstance(item, str) and item.strip():
            parsed.append(SupportNote(id=f"NOTE-{idx + 1}", content=item.strip()))

    if not parsed:
        raise ValueError("No valid notes provided")
    return parsed


def qdrant_upsert(text: Any) -> Dict[str, Any]:
    collection_name = f"hidevs_{uuid.uuid4().hex}"
    notes = _parse_notes(text)
    retriever.index_notes(collection_name, notes)
    return {"collection": collection_name, "count": len(notes)}


def qdrant_search(text: str, collection: str = "") -> List[Dict[str, Any]]:
    if not collection:
        return []
    return retriever.qdrant_search(collection, text)


class MyAgent:
    def run(self, notes: Any, text: str) -> Dict[str, Any]:
        trajectory: List[Dict[str, str]] = []
        collection_name = f"hidevs_{uuid.uuid4().hex}"

        try:
            if not isinstance(text, str) or not text.strip():
                return {
                    "status": "error",
                    "answer": "",
                    "source": "",
                    "trajectory": trajectory,
                }

            parsed_notes = _parse_notes(notes)
            retriever.index_notes(collection_name, parsed_notes)
            trajectory.append({"name": "qdrant.upsert"})

            state = agent_graph.invoke(
                {
                    "collection_name": collection_name,
                    "question": " ".join(text.strip().split()),
                    "search_query": "",
                    "attempt": 0,
                    "retrieved": [],
                    "tools": [],
                    "answer": None,
                }
            )

            for _ in state.get("tools", []):
                trajectory.append({"name": "qdrant.search"})

            ans = state.get("answer")
            if not ans:
                return {
                    "status": "error",
                    "answer": "",
                    "source": "",
                    "trajectory": trajectory,
                }

            return {
                "status": "ok",
                "answer": ans.text,
                "source": ans.source,
                "trajectory": trajectory,
            }

        except Exception:
            return {
                "status": "error",
                "answer": "",
                "source": "",
                "trajectory": trajectory,
            }
        finally:
            try:
                if retriever.client.collection_exists(collection_name):
                    retriever.client.delete_collection(collection_name)
            except Exception:
                pass
EOF

cat << 'EOF' > agent_config.yaml
ps_id: "qdrant-helpdesk-agent"

entry:
  type: "python"
  class: "app.hidevs_adapter:MyAgent"
  method: "run"
  arguments:
    docs.notes: "notes"
    question.text: "text"

input:
  schema:
    type: "object"
    required:
      - "notes"
      - "text"
    properties:
      notes:
        type: "string"
      text:
        type: "string"
  mapping:
    docs.notes: "notes"
    question.text: "text"

output:
  schema:
    type: "object"
    required:
      - "status"
      - "answer"
    properties:
      status:
        type: "string"
        enum:
          - "ok"
          - "error"
      answer:
        type: "string"
  mapping:
    report.text: "$.answer"
    answer.source: "$.source"
    run.status: "$.status"
  tool_trace: "$.trajectory"

normalizers:
  run.status:
    type: "enum_map"
    values:
      ok: "complete"
      error: "failed"

tools:
  - capability: "qdrant.upsert"
    function: "app.hidevs_adapter:qdrant_upsert"
    arguments:
      docs.notes: "text"
  - capability: "qdrant.search"
    function: "app.hidevs_adapter:qdrant_search"
    arguments:
      docs.notes: "text"

requirements:
  frameworks: []
EOF

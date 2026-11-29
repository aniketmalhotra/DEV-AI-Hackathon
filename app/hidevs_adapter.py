import json
import uuid
from typing import Any, Dict, List
from app.schemas import SupportNote
from app.vector_store import retriever
from app.agent import agent_graph


def _parse_notes(raw_notes: Any) -> List[SupportNote]:
    if isinstance(raw_notes, str):
        raw_notes = json.loads(raw_notes)
    if not isinstance(raw_notes, list) or not raw_notes:
        raise ValueError("notes must be a non-empty list or JSON string")
    parsed: List[SupportNote] = []
    for idx, item in enumerate(raw_notes):
        if isinstance(item, dict) and str(item.get("content", "")).strip():
            nid = str(item.get("id") or f"NOTE-{idx + 1}").strip()
            parsed.append(SupportNote(id=nid, content=str(item["content"]).strip()))
        elif isinstance(item, str) and item.strip():
            parsed.append(SupportNote(id=f"NOTE-{idx + 1}", content=item.strip()))
    if not parsed:
        raise ValueError("No valid notes provided")
    return parsed


def qdrant_upsert(text: Any) -> Dict[str, Any]:
    col = f"hidevs_{uuid.uuid4().hex}"
    notes = _parse_notes(text)
    retriever.index_notes(col, notes)
    return {"collection": col, "count": len(notes)}


def qdrant_search(text: str, collection: str = "") -> List[Dict[str, Any]]:
    if not collection:
        return []
    return retriever.qdrant_search(collection, text)


class MyAgent:
    def run(self, notes: Any, text: str) -> Dict[str, Any]:
        traj: List[Dict[str, str]] = []
        col = f"hidevs_{uuid.uuid4().hex}"
        try:
            if not isinstance(text, str) or not text.strip():
                return {"status": "error", "answer": "", "source": "", "trajectory": traj}
            retriever.index_notes(col, _parse_notes(notes))
            traj.append({"name": "qdrant.upsert"})
            state = agent_graph.invoke({
                "collection_name": col,
                "question": " ".join(text.strip().split()),
                "search_query": "",
                "attempt": 0,
                "retrieved": [],
                "tools": [],
                "answer": None,
            })
            for _ in state.get("tools", []):
                traj.append({"name": "qdrant.search"})
            ans = state.get("answer")
            if not ans:
                return {"status": "error", "answer": "", "source": "", "trajectory": traj}
            return {"status": "ok", "answer": ans.text, "source": ans.source, "trajectory": traj}
        except Exception:
            return {"status": "error", "answer": "", "source": "", "trajectory": traj}
        finally:
            try:
                if retriever.client.collection_exists(col):
                    retriever.client.delete_collection(col)
            except Exception:
                pass

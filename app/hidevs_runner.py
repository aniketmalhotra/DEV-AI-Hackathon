import uuid
from typing import Dict, Any, List
from app.schemas import SupportNote
from app.vector_store import retriever
from app.agent import agent_graph


class HelpDeskAgentRunner:
    def qdrant_upsert(self, collection_name: str, raw_notes: Any) -> List[SupportNote]:
        if not isinstance(raw_notes, list) or len(raw_notes) == 0:
            raise ValueError("Empty or invalid docs.notes")

        notes: List[SupportNote] = []
        for idx, item in enumerate(raw_notes):
            if isinstance(item, dict) and str(item.get("content", "")).strip():
                notes.append(
                    SupportNote(
                        id=str(item.get("id") or f"NOTE-{idx+1}").strip(),
                        content=str(item["content"]).strip(),
                    )
                )
            elif isinstance(item, str) and item.strip():
                notes.append(SupportNote(id=f"NOTE-{idx+1}", content=item.strip()))

        if not notes:
            raise ValueError("No valid note content found")

        retriever.index_notes(collection_name, notes)
        return notes

    def qdrant_search(self, collection_name: str, query: str) -> List[Dict[str, Any]]:
        return retriever.qdrant_search(collection_name, query)

    def _error_response(self, tool_trace: List[str]) -> Dict[str, Any]:
        return {
            "report": {"text": ""},
            "answer": {"source": ""},
            "run": {"status": "failed"},
            "tool_trace": tool_trace,
        }

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        tool_trace: List[str] = []
        collection_name = f"hidevs_{uuid.uuid4().hex}"

        try:
            if not isinstance(payload, dict):
                return self._error_response(tool_trace)

            docs = payload.get("docs")
            question_obj = payload.get("question")

            raw_notes = docs.get("notes") if isinstance(docs, dict) else payload.get("notes")
            question_text = (
                question_obj.get("text")
                if isinstance(question_obj, dict)
                else payload.get("question")
            )

            if not isinstance(question_text, str) or not question_text.strip():
                return self._error_response(tool_trace)

            self.qdrant_upsert(collection_name, raw_notes)
            tool_trace.append("qdrant.upsert")

            state = agent_graph.invoke(
                {
                    "collection_name": collection_name,
                    "question": " ".join(question_text.strip().split()),
                    "search_query": "",
                    "attempt": 0,
                    "retrieved": [],
                    "tools": [],
                    "answer": None,
                }
            )

            for _ in state.get("tools", []):
                tool_trace.append("qdrant.search")

            ans = state.get("answer")
            if not ans:
                return self._error_response(tool_trace)

            return {
                "report": {"text": ans.text},
                "answer": {"source": ans.source},
                "run": {"status": "complete"},
                "tool_trace": tool_trace,
            }

        except Exception:
            return self._error_response(tool_trace)
        finally:
            try:
                if retriever.client.collection_exists(collection_name):
                    retriever.client.delete_collection(collection_name)
            except Exception:
                pass

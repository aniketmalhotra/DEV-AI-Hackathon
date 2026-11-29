import uuid
from typing import Dict, Any, List
from app.schemas import SupportNote
from app.vector_store import retriever
from app.agent import agent_graph


class HelpDeskAgent:
    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        tool_trace: List[str] = []
        collection_name = f"hidevs_{uuid.uuid4().hex}"

        try:
            # 1. Extract inputs matching HiDevs contract (docs.notes, question.text)
            raw_notes = payload.get("docs", {}).get("notes") or payload.get("docs.notes") or []
            question = payload.get("question", {}).get("text") or payload.get("question.text") or ""

            if not isinstance(question, str) or not question.strip():
                raise ValueError("Invalid or empty question.text")

            notes = [
                SupportNote(id=str(n["id"]), content=str(n["content"]))
                for n in raw_notes
                if isinstance(n, dict) and "id" in n and "content" in n
            ]

            # 2. Index notes and log 'qdrant.upsert'
            retriever.index_notes(collection_name, notes)
            tool_trace.append("qdrant.upsert")

            # 3. Execute 2-attempt LangGraph retrieval
            final_state = agent_graph.invoke({
                "collection_name": collection_name,
                "question": question.strip(),
                "search_query": "",
                "attempt": 0,
                "retrieved": [],
                "tools": [],
                "answer": None,
            })

            # Map internal search calls to HiDevs' required 'qdrant.search' name
            for _ in final_state.get("tools", []):
                tool_trace.append("qdrant.search")

            ans = final_state["answer"]
            return {
                "report": {"text": ans.text},
                "answer": {"source": ans.source},
                "run": {"status": "complete"},
                "tool_trace": tool_trace,
            }

        except Exception:
            # Level 2 rule: An error reply still has every output field with an empty value
            return {
                "report": {"text": ""},
                "answer": {"source": ""},
                "run": {"status": "failed"},
                "tool_trace": tool_trace,
            }
        finally:
            if retriever.client.collection_exists(collection_name):
                retriever.client.delete_collection(collection_name)

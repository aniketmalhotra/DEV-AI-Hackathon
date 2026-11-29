cat << 'EOF' > app/agent.py
import json
import logging
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings
from app.vector_store import retriever
from app.validator import validate_evidence
from app.schemas import AnswerPayload

logger = logging.getLogger("helpdesk.agent")

class AgentState(TypedDict):
    collection_name: str
    question: str
    search_query: str
    attempt: int
    retrieved: List[Dict[str, Any]]
    tools: List[str]
    answer: AnswerPayload

def _get_llm():
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your"):
        return None
    return ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.llm_model,
        temperature=0.0,
    )

def normalize_intent(state: AgentState) -> AgentState:
    llm = _get_llm()
    if not llm:
        state["search_query"] = state["question"]
        return state

    prompt = (
        "Convert the customer support question into concise semantic search keywords. "
        "Return ONLY the search query string."
    )
    res = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=state["question"])])
    state["search_query"] = res.content.strip()
    return state

def execute_search(state: AgentState) -> AgentState:
    state["attempt"] += 1
    state["tools"].append("qdrant_search")
    results = retriever.qdrant_search(state["collection_name"], state["search_query"])
    logger.info(f"Attempt {state['attempt']} | Query: '{state['search_query']}' | Hits: {results}")
    state["retrieved"] = results
    return state

def route_after_search(state: AgentState) -> str:
    hits = state["retrieved"]
    top_score = hits[0]["score"] if hits else 0.0
    if top_score >= settings.similarity_threshold or state["attempt"] >= 2:
        return "generate"
    return "rewrite"

def rewrite_query(state: AgentState) -> AgentState:
    llm = _get_llm()
    if not llm:
        # Deterministic fallback expansion if no API key is configured
        state["search_query"] = f"troubleshooting help {state['question']}"
        return state

    prompt = (
        "The initial vector search returned weak matches. Rewrite the customer question using "
        "broader technical/support synonyms for a second search attempt. Return ONLY the rewritten query."
    )
    msg = f"Original question: {state['question']}\nPrevious search: {state['search_query']}"
    res = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=msg)])
    state["search_query"] = res.content.strip()
    return state

def generate_grounded_answer(state: AgentState) -> AgentState:
    hits = [h for h in state["retrieved"] if h["score"] >= settings.similarity_threshold]
    if not hits:
        state["answer"] = AnswerPayload(
            text="I could not find relevant documentation to answer your request.",
            source="none",
        )
        return state

    llm = _get_llm()
    if not llm:
        top = hits[0]
        state["answer"] = validate_evidence(top["content"], top["id"], hits)
        return state

    context_block = "\n".join([f"[{h['id']}]: {h['content']}" for h in hits])
    sys_prompt = (
        "You are a strict support agent. Answer the user's question in 1-2 sentences using ONLY "
        "the provided notes. Output valid JSON: {\"text\": \"...\", \"source\": \"<note_id>\"}. "
        "If none apply, set source to \"none\"."
    )
    user_prompt = f"Notes:\n{context_block}\n\nQuestion: {state['question']}"
    res = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])

    try:
        raw = res.content.strip().removeprefix("```json").removesuffix("```").strip()
        parsed = json.loads(raw)
        state["answer"] = validate_evidence(parsed.get("text", ""), parsed.get("source", "none"), hits)
    except Exception:
        top = hits[0]
        state["answer"] = validate_evidence(top["content"], top["id"], hits)
    return state

workflow = StateGraph(AgentState)
workflow.add_node("intent", normalize_intent)
workflow.add_node("search", execute_search)
workflow.add_node("rewrite", rewrite_query)
workflow.add_node("generate", generate_grounded_answer)

workflow.set_entry_point("intent")
workflow.add_edge("intent", "search")
workflow.add_conditional_edges("search", route_after_search, {"rewrite": "rewrite", "generate": "generate"})
workflow.add_edge("rewrite", "search")
workflow.add_edge("generate", END)

agent_graph = workflow.compile()
EOF

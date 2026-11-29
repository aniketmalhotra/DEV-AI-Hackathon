cat << 'EOF' > app/main.py
import uuid
import logging
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.schemas import QueryRequest, QueryResponse
from app.vector_store import retriever
from app.agent import agent_graph

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="AI Help-Desk Agent (Qdrant Retriever Sprint)", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def serve_portal():
    return FileResponse("static/index.html")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/query", response_model=QueryResponse)
def query_helpdesk(payload: QueryRequest):
    collection_name = f"session_{uuid.uuid4().hex}"
    try:
        retriever.index_notes(collection_name, payload.notes)
        initial_state = {
            "collection_name": collection_name,
            "question": payload.question,
            "search_query": "",
            "attempt": 0,
            "retrieved": [],
            "tools": [],
            "answer": None,
        }
        final_state = agent_graph.invoke(initial_state)
        return QueryResponse(answer=final_state["answer"], tools=final_state["tools"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")
    finally:
        if retriever.client.collection_exists(collection_name):
            retriever.client.delete_collection(collection_name)
EOF

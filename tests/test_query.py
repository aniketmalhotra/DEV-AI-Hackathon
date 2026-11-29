# 10. tests/test_query.py
cat << 'EOF' > tests/test_query.py
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

SAMPLE_NOTES = [
    {"id": "NOTE-101", "content": "Reset your password via the Forgot Password link on the login page."},
    {"id": "NOTE-102", "content": "Accounts lock after 5 failed login attempts for 15 minutes."},
]

def test_exact_match():
    res = client.post("/query", json={"question": "How do I reset my password?", "notes": SAMPLE_NOTES})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"]["source"] == "NOTE-101"
    assert "qdrant_search" in body["tools"]

def test_unanswerable_returns_none():
    res = client.post("/query", json={"question": "What is the price of coffee in Mars?", "notes": SAMPLE_NOTES})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"]["source"] == "none"
    assert len(body["tools"]) == 2  # Confirms 2-attempt retry cap
EOF

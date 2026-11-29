cat << 'EOF' > app/vector_store.py
import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from app.config import settings
from app.schemas import SupportNote

class QdrantRetriever:
    def __init__(self):
        self.encoder = SentenceTransformer(settings.embedding_model)
        self.dim = self.encoder.get_sentence_embedding_dimension()
        self.client = (
            QdrantClient(":memory:")
            if settings.qdrant_url == ":memory:"
            else QdrantClient(url=settings.qdrant_url)
        )

    def index_notes(self, collection_name: str, notes: List[SupportNote]) -> None:
        if self.client.collection_exists(collection_name):
            self.client.delete_collection(collection_name)

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )
        if not notes:
            return

        vectors = self.encoder.encode([n.content for n in notes]).tolist()
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload={"note_id": note.id, "content": note.content},
            )
            for note, vec in zip(notes, vectors)
        ]
        self.client.upsert(collection_name=collection_name, points=points)

    def qdrant_search(self, collection_name: str, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        if not self.client.collection_exists(collection_name):
            return []
        query_vec = self.encoder.encode(query).tolist()
        hits = self.client.query_points(
            collection_name=collection_name,
            query=query_vec,
            limit=limit,
        ).points
        return [
            {
                "id": hit.payload["note_id"],
                "content": hit.payload["content"],
                "score": float(hit.score),
            }
            for hit in hits
        ]

retriever = QdrantRetriever()
EOF

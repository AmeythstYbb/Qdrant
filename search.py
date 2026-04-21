from qdrant_client.models import Filter, FieldCondition, MatchValue
from qdrant_client import QdrantClient
import numpy as np

client = QdrantClient("localhost", port=6333)
query_vector = np.random.rand(384).tolist()

results = client.query_points(
    collection_name="my_docs",
    query=query_vector,
    query_filter=Filter(
        must=[
            FieldCondition(
                key="category",
                match=MatchValue(value="AI")
            )
        ]
    ),
    limit=5
)

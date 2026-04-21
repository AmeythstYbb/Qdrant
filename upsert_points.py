from qdrant_client.models import PointStruct
from qdrant_client import QdrantClient

import numpy as np

# 模拟 384 维向量（实际用嵌入模型生成）
vectors = np.random.rand(3, 384).tolist()
client = QdrantClient("localhost", port=6333)
client.upsert(
    collection_name="my_docs",
    points=[
        PointStruct(
            id=1,
            vector=vectors[0],
            payload={
                "title": "机器学习入门",
                "category": "AI"
            }
        ),
        PointStruct(id=2, vector=vectors[1],
            payload={"title": "深度学习实战", "category": "AI"}),
        PointStruct(id=3, vector=vectors[2],
            payload={"title": "Python 数据分析", "category": "Data"}),
    ]
)
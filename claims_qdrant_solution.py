import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from qdrant_client import QdrantClient, models


@dataclass
class PlanDoc:
    doc_id: str
    doc_title: str
    doc_version: str
    insurance_type: str
    effective_date: str
    status: str
    content: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    section_path: str


# A lightweight rule-based splitter for Chinese policy documents.
def split_by_sections(content: str) -> list[tuple[str, str]]:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    sections: list[tuple[str, str]] = []

    current_title = "未命名章节"
    buffer: list[str] = []
    title_pattern = re.compile(r"^(第[一二三四五六七八九十百千0-9]+[章节条]|[一二三四五六七八九十]+、|\d+\.)")

    for line in lines:
        if title_pattern.match(line):
            if buffer:
                sections.append((current_title, "\n".join(buffer)))
                buffer = []
            current_title = line
        else:
            buffer.append(line)

    if buffer:
        sections.append((current_title, "\n".join(buffer)))

    if not sections and content.strip():
        sections = [("全文", content.strip())]

    return sections


def secondary_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    # Sentence-aware fallback split.
    sentences = re.split(r"(?<=[。；！？])", text)
    chunks: list[str] = []
    current = ""

    for s in sentences:
        if not s:
            continue
        if len(current) + len(s) <= chunk_size:
            current += s
        else:
            if current:
                chunks.append(current.strip())
                tail = current[-overlap:] if overlap > 0 else ""
                current = tail + s
            else:
                chunks.append(s[:chunk_size].strip())
                current = s[chunk_size - overlap :]

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_document(doc: PlanDoc, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    sections = split_by_sections(doc.content)
    out: list[Chunk] = []
    counter = 1

    for section_title, section_text in sections:
        parts = secondary_split(section_text, chunk_size=chunk_size, overlap=overlap)
        for part in parts:
            chunk_id = f"{doc.doc_id}#ch{counter:04d}"
            out.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    text=part,
                    section_path=section_title,
                )
            )
            counter += 1

    return out


def extract_keywords(text: str) -> list[str]:
    candidates = ["理赔", "流程", "材料", "时效", "赔付", "免责", "申请", "审核"]
    return [k for k in candidates if k in text]


def build_points(
    doc: PlanDoc,
    chunks: list[Chunk],
    embed_fn: Callable[[list[str]], list[list[float]]],
) -> list[models.PointStruct]:
    texts = [c.text for c in chunks]
    vectors = embed_fn(texts)
    now = datetime.now(timezone.utc).isoformat()

    points: list[models.PointStruct] = []
    for i, (chunk, vec) in enumerate(zip(chunks, vectors), start=1):
        payload = {
            "doc_id": doc.doc_id,
            "doc_title": doc.doc_title,
            "doc_version": doc.doc_version,
            "insurance_type": doc.insurance_type,
            "chunk_id": chunk.chunk_id,
            "chunk_text": chunk.text,
            "section_path": chunk.section_path,
            "keywords": extract_keywords(chunk.text),
            "effective_date": doc.effective_date,
            "status": doc.status,
            "updated_at": now,
        }
        points.append(models.PointStruct(id=i, vector=vec, payload=payload))

    return points


def expand_query(query: str) -> list[str]:
    query = query.strip()
    if not query:
        return []

    generic_patterns = ["查询理赔方案", "我要查询理赔方案", "理赔方案"]
    if any(p in query for p in generic_patterns):
        return [
            "理赔方案 流程",
            "理赔材料 清单",
            "理赔时效",
            "赔付标准",
            "免责条款",
        ]
    return [query]


def dedupe_hits(hits: list[models.ScoredPoint]) -> list[models.ScoredPoint]:
    seen = set()
    out = []
    for h in hits:
        payload = h.payload or {}
        key = payload.get("chunk_id") or h.id
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def search_claim_plans(
    client: QdrantClient,
    collection_name: str,
    query: str,
    embed_fn: Callable[[list[str]], list[list[float]]],
    insurance_type: str | None = None,
    top_k_each: int = 10,
    final_k: int = 6,
):
    rewrites = expand_query(query)
    if not rewrites:
        return []

    must_filters: list[models.FieldCondition] = [
        models.FieldCondition(key="status", match=models.MatchValue(value="active"))
    ]
    if insurance_type:
        must_filters.append(
            models.FieldCondition(key="insurance_type", match=models.MatchValue(value=insurance_type))
        )

    query_filter = models.Filter(must=must_filters)

    merged_hits: list[models.ScoredPoint] = []
    for rq in rewrites:
        qv = embed_fn([rq])[0]
        hits = client.query_points(
            collection_name=collection_name,
            query_vector=qv,
            limit=top_k_each,
            query_filter=query_filter,
            with_payload=True,
        )
        merged_hits.extend(hits)

    merged_hits.sort(key=lambda x: x.score, reverse=True)
    unique_hits = dedupe_hits(merged_hits)
    return unique_hits[:final_k]


def create_collection(client: QdrantClient, collection_name: str, vector_size: int):
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
    )

    # Payload indexes for frequent filtering.
    client.create_payload_index(collection_name, field_name="status", field_schema="keyword")
    client.create_payload_index(collection_name, field_name="insurance_type", field_schema="keyword")
    client.create_payload_index(collection_name, field_name="doc_id", field_schema="keyword")
    client.create_payload_index(collection_name, field_name="effective_date", field_schema="datetime")


def simple_demo_embed(texts: list[str]) -> list[list[float]]:
    # Demo-only deterministic vectorizer. Replace with real embedding in production.
    vecs = []
    dim = 16
    for t in texts:
        base = [0.0] * dim
        for i, ch in enumerate(t):
            base[i % dim] += (ord(ch) % 97) / 97.0
        norm = sum(x * x for x in base) ** 0.5 or 1.0
        vecs.append([x / norm for x in base])
    return vecs


def main():
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection_name = os.getenv("QDRANT_COLLECTION", "claims_plan_chunks")

    doc = PlanDoc(
        doc_id="plan_001",
        doc_title="理赔方案1-xxxx",
        doc_version="v2026.03",
        insurance_type="医疗险",
        effective_date="2026-01-01T00:00:00Z",
        status="active",
        content="""
第一章 总则
本方案用于规范理赔流程与材料要求。
第二章 理赔流程
理赔申请提交后，进入资料审核与责任认定。
第三章 材料要求
理赔申请书、身份证明、医疗费用票据、病历资料。
第四章 时效要求
材料齐全后5个工作日内完成审核。
第五章 免责条款
非保障责任范围内的不予赔付。
""".strip(),
    )

    chunks = chunk_document(doc, chunk_size=120, overlap=20)
    vectors = simple_demo_embed([c.text for c in chunks])
    vector_size = len(vectors[0])

    client = QdrantClient(url=qdrant_url)
    create_collection(client, collection_name, vector_size)

    points = build_points(doc, chunks, simple_demo_embed)
    client.upsert(collection_name=collection_name, points=points)

    query = "我要查询理赔方案"
    hits = search_claim_plans(
        client=client,
        collection_name=collection_name,
        query=query,
        embed_fn=simple_demo_embed,
        insurance_type="医疗险",
        top_k_each=10,
        final_k=6,
    )

    print("=== 查询结果 ===")
    print(f"query: {query}")
    for i, h in enumerate(hits, start=1):
        p = h.payload or {}
        print(f"{i}. score={h.score:.4f} | {p.get('section_path')} | {p.get('chunk_text')}")


if __name__ == "__main__":
    main()

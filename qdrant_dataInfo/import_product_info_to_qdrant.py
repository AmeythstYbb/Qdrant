#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Import grouped product info records into Qdrant.

Rules implemented from the requirement:
1. Records with the same "报价责任ID" are merged into one point.
2. Raw text template:
   这是一个产品信息，产品类型为{product_type}，保险产品内容{content1}，{content2}...
3. Build payload using schema template (schemal.json):
   - _system: generated semantics metadata
   - structured_data: fields extracted from template content
   - raw_data: generated natural language
   - vector: embedding from raw_data using free local fastembed model
4. Upsert into Qdrant collection "_product_info".
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


DEFAULT_QDRANT_URL = "http://192.168.110.120:31885"
DEFAULT_QDRANT_API_KEY = "qdrant-local"
DEFAULT_COLLECTION = "_product_info"
DEFAULT_ENTITY_NAME = "product_info"
DEFAULT_MODEL_NAME = "text-embedding-v4"
DEFAULT_EMBEDDING_DIMENSIONS = 1536
DEFAULT_EMBEDDING_BASE_URL = os.environ.get(
    "DASHSCOPE_BASE_URL",
    os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)
DEFAULT_EMBEDDING_API_KEY = os.environ.get(
    "DASHSCOPE_API_KEY",
    os.environ.get("OPENAI_API_KEY", ""),
)

DEFAULT_INPUT_FILE = Path(__file__).with_name("product_info.json")
DEFAULT_SCHEMA_FILE = Path(__file__).with_name("schemal.json")
DEFAULT_PREVIEW_FILE = Path(__file__).with_name("product_info_points.preview.json")


FIELD_ALIASES = {
    "quote_plan_id": ["报价方案ID", "报价方案id", "quote_plan_id", "plan_id"],
    "quote_responsibility_id": ["报价责任ID", "报价责任id", "quote_responsibility_id", "responsibility_id"],
    "medical_type": ["医疗类型", "medical_type"],
    "payment_type": ["赔付类型", "payment_type"],
    "insurance_product_id": ["保险产品ID", "insurance_product_id", "product_id"],
    "insurance_product": ["保险产品", "insurance_product", "product_name"],
    "insurance_product_type": ["保险产品类型", "insurance_product_type"],
    "insurance_product_content": ["保险产品内容", "insurance_product_content", "content"],
    "insurance_product_price": ["保险产品售价", "insurance_product_price", "price"],
    "insurer_name": ["保险公司", "承保公司", "insurer_name", "company_name"],
}

_NUMBER_PATTERN = r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)"


def _clean_sys_path() -> None:
    """
    Prevent local folder names from shadowing stdlib/site packages
    (e.g. ./contextvars).
    """
    cwd = str(Path.cwd().resolve())
    script_dir = str(Path(__file__).resolve().parent)
    while "" in sys.path:
        sys.path.remove("")
    while cwd in sys.path:
        sys.path.remove(cwd)
    if cwd != script_dir:
        sys.path.append(cwd)


def load_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return data


def normalize_key(key: str) -> str:
    return re.sub(r"[\s_\-:：()（）\[\]{}]+", "", str(key)).lower()


def pick_value(record: dict[str, Any], aliases: list[str]) -> Any:
    for alias in aliases:
        if alias in record:
            value = record[alias]
            if value not in (None, ""):
                return value
    normalized = {normalize_key(k): v for k, v in record.items()}
    for alias in aliases:
        value = normalized.get(normalize_key(alias))
        if value not in (None, ""):
            return value
    return None


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def as_float(num_text: str | None) -> float | None:
    if not num_text:
        return None
    try:
        return float(num_text.replace(",", ""))
    except ValueError:
        return None


def clean_content_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace("％", "%")
    cleaned = cleaned.strip("，,。；; ")
    return cleaned


def infer_product_type(group_records: list[dict[str, Any]]) -> str:
    """
    Product type is taken directly from JSON field "医疗类型".
    """
    for record in group_records:
        medical_type = as_text(pick_value(record, FIELD_ALIASES["medical_type"]))
        if medical_type:
            return medical_type
    return "未知"


def parse_insurance_amount(value: Any) -> float:
    """
    Parse insurance amount from "保险产品售价".
    Null/empty/unparseable values are normalized to 0.
    """
    raw = as_text(value)
    if not raw:
        return 0.0
    if raw.lower() in {"null", "none", "nan"}:
        return 0.0

    match = re.search(_NUMBER_PATTERN, raw.replace(",", ""))
    if not match:
        return 0.0
    amount = as_float(match.group(1))
    return amount if amount is not None else 0.0


def get_insurance_amount_for_group(group_records: list[dict[str, Any]]) -> tuple[float, str]:
    """
    Pick first non-empty "保险产品售价" in group.
    Return numeric value for structured_data and text value for raw_data.
    """
    for record in group_records:
        raw_price = pick_value(record, FIELD_ALIASES["insurance_product_price"])
        raw_text = as_text(raw_price)
        if not raw_text or raw_text.lower() in {"null", "none", "nan"}:
            continue

        amount = parse_insurance_amount(raw_text)
        match = re.search(_NUMBER_PATTERN, raw_text.replace(",", ""))
        amount_text = match.group(1) if match else raw_text
        return amount, amount_text
    return 0.0, "0"


def extract_structured_fields(
    product_type: str,
    product_contents: list[str],
    insurance_amount: float,
    base_record: dict[str, Any],
) -> dict[str, Any]:
    amount: float | None = None
    deductible: float | None = None
    payment_ratio: float | None = None
    extended_payment_ratio: dict[str, float] = {}

    for text in product_contents:
        current = text.replace("％", "%")

        deductible_match = re.search(r"(?:年)?免赔额\s*" + _NUMBER_PATTERN, current)
        if deductible_match:
            deductible = as_float(deductible_match.group(1))

        amount_match = re.search(r"(?:保额|保障额度?)\s*" + _NUMBER_PATTERN, current)
        if amount_match:
            amount = as_float(amount_match.group(1))

        ext_ratio_match = re.search(r"扩展([^\s，,]+?)赔付比例\s*" + _NUMBER_PATTERN + r"\s*%", current)
        if ext_ratio_match:
            ext_type = ext_ratio_match.group(1)
            ext_ratio = as_float(ext_ratio_match.group(2))
            if ext_type and ext_ratio is not None:
                extended_payment_ratio[ext_type] = ext_ratio
            continue

        ratio_match = re.search(r"赔付比例\s*" + _NUMBER_PATTERN + r"\s*%", current)
        if ratio_match:
            payment_ratio = as_float(ratio_match.group(1))

    structured = {
        "product_type": product_type,
        "amount": amount,
        "deductible": deductible,
        "payment_ratio": payment_ratio,
        "insurance_amount": int(insurance_amount) if insurance_amount.is_integer() else insurance_amount,
        "insurance_product_price": int(insurance_amount) if insurance_amount.is_integer() else insurance_amount,
        "insurer_name": as_text(pick_value(base_record, FIELD_ALIASES["insurer_name"])) or None,
        "quote_plan_id": as_text(pick_value(base_record, FIELD_ALIASES["quote_plan_id"])) or None,
        "quote_responsibility_id": as_text(
            pick_value(base_record, FIELD_ALIASES["quote_responsibility_id"])
        )
        or None,
        "insurance_product_id": as_text(
            pick_value(base_record, FIELD_ALIASES["insurance_product_id"])
        )
        or None,
        "insurance_product": as_text(pick_value(base_record, FIELD_ALIASES["insurance_product"])) or None,
        "insurance_product_type": as_text(
            pick_value(base_record, FIELD_ALIASES["insurance_product_type"])
        )
        or None,
        "payment_type": as_text(pick_value(base_record, FIELD_ALIASES["payment_type"])) or None,
        "insurance_product_contents": product_contents,
        "extended_payment_ratio": extended_payment_ratio or None,
    }
    return structured


def build_raw_data(product_type: str, product_contents: list[str], insurance_amount_text: str) -> str:
    joined = "，".join(product_contents) if product_contents else "暂无"
    return (
        f"这是一个产品信息，产品类型为{product_type}，"
        f"保险产品内容{joined}，保险金额{insurance_amount_text}元。"
    )


def group_by_responsibility(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        key = as_text(pick_value(record, FIELD_ALIASES["quote_responsibility_id"]))
        if not key:
            fallback_id = as_text(record.get("id")) or f"row_{index}"
            key = f"_missing_quote_responsibility_id_{fallback_id}"
        grouped[key].append(record)
    return dict(grouped)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def embed_texts(
    texts: list[str],
    model_name: str,
    dimensions: int | None,
    api_key: str,
    base_url: str,
) -> list[list[float]]:
    """
    Call a DashScope/OpenAI-compatible embeddings endpoint.
    """
    if not api_key:
        raise ValueError(
            "Embedding API key is required. Set DASHSCOPE_API_KEY/OPENAI_API_KEY or pass --embedding-api-key."
        )

    request_url = base_url.rstrip("/") + "/embeddings"
    request_body: dict[str, Any] = {"input": texts, "model": model_name}
    if dimensions is not None:
        request_body["dimensions"] = dimensions
    payload = json.dumps(request_body).encode("utf-8")
    request = urllib.request.Request(
        request_url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Embedding request failed: status={exc.code}, body={error_body}"
        ) from exc

    data = json.loads(response_body).get("data", [])
    if not isinstance(data, list) or len(data) != len(texts):
        raise RuntimeError("Embedding response size mismatch.")

    sorted_items = sorted(data, key=lambda item: item.get("index", 0))
    vectors = [item.get("embedding") for item in sorted_items]
    if not all(isinstance(vector, list) for vector in vectors):
        raise RuntimeError("Embedding response is missing vector data.")
    return vectors


def build_system_block(
    schema_system: dict[str, Any],
    group_id: str,
    group_size: int,
    source_file: Path,
) -> dict[str, Any]:
    current_ts = now_iso()
    result = copy.deepcopy(schema_system) if isinstance(schema_system, dict) else {}
    result.update(
        {
            "tenant_id": result.get("tenant_id") or "tenant_default",
            "owner_id": result.get("owner_id") or "product_info_importer",
            "department_id": result.get("department_id") or "insurance",
            "is_deleted": 0,
            "created_at": current_ts,
            "created_by": "product_info_importer",
            "update_at": current_ts,
            "update_by": "product_info_importer",
            "channel_id": result.get("channel_id") or DEFAULT_COLLECTION,
            "source_file": source_file.name,
            "group_record_count": group_size,
            "group_key": group_id,
        }
    )
    return result


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    recreate: bool,
) -> None:
    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)
    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"[INFO] Collection created: {collection_name} (dim={vector_size})")
        return

    info = client.get_collection(collection_name)
    vectors_cfg = info.config.params.vectors
    if isinstance(vectors_cfg, dict):
        first_cfg = next(iter(vectors_cfg.values()))
        existing_dim = int(first_cfg.size)
    else:
        existing_dim = int(vectors_cfg.size)

    if existing_dim == vector_size:
        return

    if recreate:
        client.recreate_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(
            f"[WARN] Collection recreated due to vector dim mismatch: "
            f"{existing_dim} -> {vector_size}"
        )
        return

    raise RuntimeError(
        f"Collection '{collection_name}' vector size mismatch: "
        f"existing={existing_dim}, new={vector_size}. "
        f"Use --recreate if you want to recreate collection."
    )


def build_documents(
    records: list[dict[str, Any]],
    schema_template: dict[str, Any],
    embedding_model: str,
    embedding_dimensions: int | None,
    embedding_api_key: str,
    embedding_base_url: str,
    source_file: Path,
) -> list[dict[str, Any]]:
    grouped = group_by_responsibility(records)
    docs_no_vector: list[dict[str, Any]] = []
    raw_texts: list[str] = []

    for group_id, group_records in grouped.items():
        first_record = group_records[0]
        product_type = infer_product_type(group_records)
        insurance_amount, insurance_amount_text = get_insurance_amount_for_group(group_records)
        contents: list[str] = []

        for item in group_records:
            content = as_text(pick_value(item, FIELD_ALIASES["insurance_product_content"]))
            if content:
                contents.append(clean_content_text(content))

        structured_from_content = extract_structured_fields(
            product_type=product_type,
            product_contents=contents,
            insurance_amount=insurance_amount,
            base_record=first_record,
        )
        raw_data = build_raw_data(
            product_type=product_type,
            product_contents=contents,
            insurance_amount_text=insurance_amount_text,
        )

        structured_data = copy.deepcopy(schema_template.get("structured_data", {}))
        if not isinstance(structured_data, dict):
            structured_data = {}
        structured_data.update(structured_from_content)

        doc = copy.deepcopy(schema_template)
        doc["id"] = str(uuid.uuid4())
        doc["data_id"] = f"{DEFAULT_ENTITY_NAME}.{group_id}"
        doc["entity_name"] = DEFAULT_ENTITY_NAME
        doc["object_type"] = "document"
        doc["raw_data"] = raw_data
        doc["structured_data"] = structured_data
        doc["_system"] = build_system_block(
            schema_system=schema_template.get("_system", {}),
            group_id=group_id,
            group_size=len(group_records),
            source_file=source_file,
        )
        docs_no_vector.append(doc)
        raw_texts.append(raw_data)

    vectors = embed_texts(
        texts=raw_texts,
        model_name=embedding_model,
        dimensions=embedding_dimensions,
        api_key=embedding_api_key,
        base_url=embedding_base_url,
    )
    docs: list[dict[str, Any]] = []
    for doc, vector in zip(docs_no_vector, vectors):
        vector_list = [float(v) for v in vector]
        doc["vector"] = vector_list
        docs.append(doc)
    return docs


def save_preview(docs: list[dict[str, Any]], output_file: Path) -> None:
    output_file.write_text(
        json.dumps({"points": docs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] Preview written: {output_file}")


def upsert_documents(
    client: QdrantClient,
    collection_name: str,
    docs: list[dict[str, Any]],
) -> None:
    points: list[PointStruct] = []
    for doc in docs:
        point_id = doc["id"]
        vector = doc["vector"]
        payload = {k: v for k, v in doc.items() if k not in {"id", "vector"}}
        points.append(PointStruct(id=point_id, vector=vector, payload=payload))

    client.upsert(collection_name=collection_name, points=points, wait=True)
    print(f"[INFO] Upsert complete: {len(points)} points -> {collection_name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Format product_info.json and import into Qdrant by 报价责任ID grouping."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE, help="Input product_info.json path")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_FILE, help="Schema template JSON path")
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW_FILE, help="Preview output JSON path")
    parser.add_argument("--url", default=DEFAULT_QDRANT_URL, help="Qdrant URL")
    parser.add_argument("--api-key", default=DEFAULT_QDRANT_API_KEY, help="Qdrant API key")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Qdrant collection name")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Embedding model name")
    parser.add_argument(
        "--embedding-dimensions",
        type=int,
        default=DEFAULT_EMBEDDING_DIMENSIONS,
        help="Embedding vector dimensions",
    )
    parser.add_argument(
        "--embedding-api-key",
        default=DEFAULT_EMBEDDING_API_KEY,
        help="DashScope/OpenAI-compatible embedding API key",
    )
    parser.add_argument(
        "--embedding-base-url",
        default=DEFAULT_EMBEDDING_BASE_URL,
        help="DashScope/OpenAI-compatible embedding base URL",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only generate preview JSON, do not write to Qdrant")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate collection if vector dimension mismatch",
    )
    return parser.parse_args()


def main() -> None:
    _clean_sys_path()
    args = parse_args()

    input_data = load_json(args.input)
    schema_template = load_json(args.schema)
    records = input_data.get("RECORDS", [])
    if not isinstance(records, list):
        raise ValueError(f"Input JSON must contain list field 'RECORDS': {args.input}")
    if not records:
        raise ValueError(f"No records found in: {args.input}")

    print(f"[INFO] Using embedding model: {args.model}")
    docs = build_documents(
        records=records,
        schema_template=schema_template,
        embedding_model=args.model,
        embedding_dimensions=args.embedding_dimensions,
        embedding_api_key=args.embedding_api_key,
        embedding_base_url=args.embedding_base_url,
        source_file=args.input,
    )
    save_preview(docs=docs, output_file=args.preview)

    sample = docs[0]
    vector_dim = len(sample["vector"])
    print(f"[INFO] Generated {len(docs)} grouped docs, vector_dim={vector_dim}")
    print(f"[INFO] Sample raw_data: {sample['raw_data']}")

    if args.dry_run:
        print("[INFO] Dry-run enabled, skip Qdrant upsert.")
        return

    client = QdrantClient(url=args.url, api_key=args.api_key, timeout=60)
    ensure_collection(
        client=client,
        collection_name=args.collection,
        vector_size=vector_dim,
        recreate=args.recreate,
    )
    upsert_documents(client=client, collection_name=args.collection, docs=docs)


if __name__ == "__main__":
    main()

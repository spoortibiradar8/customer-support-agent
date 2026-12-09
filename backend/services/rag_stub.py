from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import streamlit as st

from backend.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    EVAL_PATH,
    KB_PRODUCT_MAP_PATH,
    MAX_PDF_SIZE_BYTES,
    SAMPLE_PDFS_DIR,
)

COLLECTION_NAME = CHROMA_COLLECTION_NAME
MODEL_NAME = EMBEDDING_MODEL_NAME
MAX_FILE_SIZE_BYTES = MAX_PDF_SIZE_BYTES

SAMPLE_DOC_NAMES = {
    "account_and_password_faq.pdf",
    "returns_and_refunds.pdf",
    "shipping_and_delivery.pdf",
}


import re

def _strip_pdf_running_headers(text: str) -> str:
    """Remove repetitive PDF running headers like 'NovaCart | Sample Support Knowledge Base Page 4'."""
    cleaned = re.sub(
        r"\b[A-Za-z0-9\s]+\|\s*Sample Support Knowledge Base\s*Page\s*\d+\b",
        " ",
        text or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\b[A-Z0-9\s\-]+\(SAMPLE DATA\)\s*", " ", cleaned)
    return " ".join(cleaned.split()).strip()


def clean_excerpt(text: str, max_chars: int = 300) -> str:
    """Return a clean passage excerpt trimmed on sentence/word boundaries without mid-word cuts."""
    clean = _strip_pdf_running_headers(text)
    if not clean:
        return ""
    # If chunk starts mid-sentence (lowercase word), advance to the next complete sentence if near the start
    if clean[0].islower():
        dot_idx = clean.find(". ")
        if 0 < dot_idx < 120 and dot_idx + 2 < len(clean):
            clean = clean[dot_idx + 2 :].strip()
    if len(clean) <= max_chars:
        return clean
    truncated = clean[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars // 2:
        truncated = truncated[:last_space]
    return truncated.rstrip(" ,;:-") + "..."


def _load_product_map() -> dict[str, str]:
    """Load persisted document -> product_tag mapping."""
    if not KB_PRODUCT_MAP_PATH.exists():
        return {}
    try:
        data = json.loads(KB_PRODUCT_MAP_PATH.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_product_map(mapping: dict[str, str]) -> None:
    """Persist document -> product_tag mapping."""
    KB_PRODUCT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    KB_PRODUCT_MAP_PATH.write_text(json.dumps(mapping, indent=2), encoding="utf-8")


def set_doc_product_tag(doc_name: str, product_tag: str | None) -> None:
    """Associate a document name with a product/KB tag."""
    mapping = _load_product_map()
    clean_tag = (product_tag or "").strip() or "General"
    mapping[doc_name] = clean_tag
    _save_product_map(mapping)


def _infer_default_tag(doc_name: str) -> str:
    """Infer a sensible default product tag when none was explicitly stored."""
    low = (doc_name or "").lower()
    if doc_name in SAMPLE_DOC_NAMES or low.startswith("acme"):
        return "Acme"
    if "novacar" in low:
        return "NovaCar" if "novacart" not in low else "NovaCart"
    return "General"


def get_doc_products() -> dict[str, str]:
    """Return doc_name -> product_tag map combining persisted tags and Chroma metadata."""
    mapping = _load_product_map()
    try:
        collection = get_collection()
        if collection.count() > 0:
            records = collection.get(include=["metadatas"])
            for meta in records.get("metadatas") or []:
                if not isinstance(meta, dict):
                    continue
                doc = meta.get("doc_name")
                tag = meta.get("product_tag")
                if doc and doc not in mapping:
                    inferred = _infer_default_tag(doc)
                    if tag and not (str(tag) == "General" and inferred != "General"):
                        mapping[doc] = str(tag)
                    else:
                        mapping[doc] = inferred
    except Exception:
        pass

    for doc in SAMPLE_DOC_NAMES:
        if doc in mapping and not mapping[doc]:
            mapping[doc] = "Acme"
    return mapping


def _tag_matches_product(tag: str, session_product: str) -> bool:
    """Check whether a document's product tag belongs to the session's product."""
    t = (tag or "").strip().lower()
    p = (session_product or "").strip().lower()
    if not p:
        return True
    if t in ("general", "all", "shared"):
        return True
    if not t:
        return False
    if t == p or t in p or p in t:
        return True
    # Token overlap (ignoring generic words like 'store', 'app', 'online')
    generic = {"store", "online", "app", "portal", "service", "product", "system", "the", "and"}
    t_tokens = {w for w in t.split() if len(w) >= 3 and w not in generic}
    p_tokens = {w for w in p.split() if len(w) >= 3 and w not in generic}
    return bool(t_tokens & p_tokens)


def get_docs_for_product(product: str | None) -> list[str]:
    """Return document filenames scoped to the given product (or all if product is None)."""
    all_docs = stats().get("documents", [])
    if not product or not str(product).strip():
        return all_docs

    doc_tags = get_doc_products()
    matched: list[str] = []
    for doc in all_docs:
        tag = doc_tags.get(doc)
        if not tag:
            tag = "Acme" if doc in SAMPLE_DOC_NAMES else "General"
        if _tag_matches_product(tag, str(product)):
            matched.append(doc)
    return matched


@st.cache_resource(show_spinner=False)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner=False)
def get_chroma_client() -> chromadb.PersistentClient:
    """Load and cache the ChromaDB persistent client."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    """Return the support_kb ChromaDB collection configured for cosine distance."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into windows of at most `size` characters with `overlap` characters."""
    clean_text = " ".join(text.split())
    if not clean_text:
        return []

    if len(clean_text) <= size:
        return [clean_text]

    step = max(1, size - overlap)
    chunks = []
    start = 0
    while start < len(clean_text):
        end = min(start + size, len(clean_text))
        chunk = clean_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(clean_text):
            break
        start += step

    return chunks


def ingest_pdfs(files: list[Any], product_tag: str | None = None) -> dict[str, Any]:
    """Ingest multiple support PDFs, chunk, embed, and store in ChromaDB.

    Re-uploading the same PDF produces deterministic IDs based on file hash,
    updating existing records without creating duplicates.
    """
    collection = get_collection()
    model = get_embedding_model()

    added = 0
    ok_files: list[str] = []
    errors: list[str] = []

    for file in files:
        file_name = getattr(file, "name", "document.pdf")
        resolved_tag = (product_tag or "").strip()
        if not resolved_tag:
            resolved_tag = _infer_default_tag(file_name)

        try:
            raw_bytes = file.getvalue() if hasattr(file, "getvalue") else file.read()
        except Exception as exc:
            errors.append(f"Failed to read '{file_name}': {exc}")
            continue

        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            errors.append(
                f"File '{file_name}' exceeds 20 MB limit ({len(raw_bytes) / (1024*1024):.1f} MB)."
            )
            continue

        file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]

        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
        except Exception as exc:
            errors.append(f"Could not parse '{file_name}' as PDF: {exc}")
            continue

        file_text_chunks: list[dict[str, Any]] = []

        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            page_chunks = chunk_text(page_text, size=500, overlap=50)

            for chunk_idx, chunk in enumerate(page_chunks):
                chunk_id = f"{file_hash}_p{page_idx}_c{chunk_idx}"
                file_text_chunks.append({
                    "id": chunk_id,
                    "text": chunk,
                    "metadata": {
                        "doc_name": file_name,
                        "source": file_name,
                        "page": page_idx,
                        "chunk_idx": chunk_idx,
                        "file_hash": file_hash,
                        "product_tag": resolved_tag,
                    },
                })

        if not file_text_chunks:
            errors.append(
                f"File '{file_name}' contains no extractable text. Scanned (image-only) PDFs are not supported."
            )
            continue

        ids = [item["id"] for item in file_text_chunks]
        documents = [item["text"] for item in file_text_chunks]
        metadatas = [item["metadata"] for item in file_text_chunks]

        embeddings = model.encode(documents).tolist()

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        set_doc_product_tag(file_name, resolved_tag)
        added += len(file_text_chunks)
        ok_files.append(file_name)

    return {
        "added": added,
        "total": collection.count(),
        "files": ok_files,
        "errors": errors,
    }


def retrieve(
    query: str,
    k: int = 3,
    product: str | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks matching the query using cosine similarity.

    When `product` is specified, scopes search strictly to documents tagged for
    that product (or 'General'), preventing cross-product leakage (e.g. Acme FAQs
    leaking into a NovaCar session).
    """
    clean_query = query.strip()
    if not clean_query:
        return []

    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    query_kwargs: dict[str, Any] = {
        "n_results": min(k, total),
        "include": ["documents", "metadatas", "distances"],
    }

    if product and str(product).strip():
        matching_docs = get_docs_for_product(product)
        if not matching_docs:
            return []
        if len(matching_docs) == 1:
            query_kwargs["where"] = {"doc_name": matching_docs[0]}
        else:
            query_kwargs["where"] = {"doc_name": {"$in": matching_docs}}

    model = get_embedding_model()
    query_embedding = model.encode([clean_query]).tolist()
    query_kwargs["query_embeddings"] = query_embedding

    results = collection.query(**query_kwargs)

    raw_ids = results.get("ids")
    ids = raw_ids[0] if raw_ids and len(raw_ids) > 0 else []

    raw_docs = results.get("documents")
    documents = raw_docs[0] if raw_docs and len(raw_docs) > 0 else []

    raw_metas = results.get("metadatas")
    metadatas = raw_metas[0] if raw_metas and len(raw_metas) > 0 else []

    raw_dists = results.get("distances")
    distances = raw_dists[0] if raw_dists and len(raw_dists) > 0 else []

    doc_tags = _load_product_map()
    hits = []
    n = min(len(documents), len(distances))
    for idx in range(n):
        doc = documents[idx]
        dist = distances[idx]
        meta = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
        chunk_id = ids[idx] if idx < len(ids) and ids[idx] else (meta.get("chunk_id") if meta else None)

        score = round(float(1.0 - dist), 4)
        if min_score is not None and score < min_score:
            continue

        doc_name = meta.get("doc_name", meta.get("source", "Unknown")) if meta else "Unknown"
        page = meta.get("page", 1) if meta else 1
        tag = meta.get("product_tag") or doc_tags.get(doc_name) or ("Acme" if doc_name in SAMPLE_DOC_NAMES else "General")

        hits.append({
            "chunk_id": chunk_id,
            "text": doc,
            "clean_excerpt": clean_excerpt(doc, max_chars=300),
            "doc_name": doc_name,
            "source": doc_name,
            "page": page,
            "score": score,
            "product_tag": tag,
        })

    hits.sort(key=lambda hit: hit["score"], reverse=True)
    return hits[:k]


def stats() -> dict[str, Any]:
    """Return total chunk count and list of unique indexed document names."""
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return {"total": 0, "chunks": 0, "documents": [], "files": []}

    records = collection.get(include=["metadatas"])
    metas = records.get("metadatas", [])
    doc_names = sorted(list({
        m.get("doc_name")
        for m in metas
        if m and m.get("doc_name")
    }))

    return {
        "total": count,
        "chunks": count,
        "documents": doc_names,
        "files": doc_names,
    }


def get_doc_table_data() -> list[dict[str, Any]]:
    """Return detailed table of indexed documents: File, Product, Pages, Snippets."""
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    records = collection.get(include=["metadatas"])
    metas = records.get("metadatas", [])
    persisted_tags = _load_product_map()

    doc_map: dict[str, dict[str, Any]] = {}
    for m in metas:
        if not m:
            continue
        doc = m.get("doc_name", "Unknown")
        page = m.get("page", 1)
        if doc not in doc_map:
            tag = persisted_tags.get(doc) or m.get("product_tag") or ("Acme" if doc in SAMPLE_DOC_NAMES else "General")
            doc_map[doc] = {"pages": set(), "chunks": 0, "product": tag}
        doc_map[doc]["pages"].add(page)
        doc_map[doc]["chunks"] += 1

    rows = []
    for doc in sorted(doc_map.keys()):
        rows.append({
            "File": doc,
            "Product": doc_map[doc]["product"],
            "Pages": len(doc_map[doc]["pages"]),
            "Snippets": doc_map[doc]["chunks"],
            "Chunks": doc_map[doc]["chunks"],
        })
    return rows


def delete_document(doc_name: str) -> bool:
    """Delete all chunks for a specific document by file name."""
    collection = get_collection()
    try:
        collection.delete(where={"doc_name": doc_name})
        mapping = _load_product_map()
        if doc_name in mapping:
            mapping.pop(doc_name, None)
            _save_product_map(mapping)
        return True
    except Exception:
        return False


def load_sample_pdfs() -> dict[str, Any]:
    """Ingest every PDF in data/sample_pdfs/ skipping ones already indexed."""
    sample_dir = SAMPLE_PDFS_DIR
    if not sample_dir.exists():
        return {"added": 0, "skipped": 0, "files": [], "errors": []}

    current_docs = set(stats().get("documents", []))
    to_ingest = []
    skipped = []

    class DiskPdfFile:
        def __init__(self, p: Path):
            self.name = p.name
            self._data = p.read_bytes()

        def getvalue(self) -> bytes:
            return self._data

    for p in sorted(sample_dir.glob("*.pdf")):
        if p.name in current_docs:
            skipped.append(p.name)
        else:
            to_ingest.append(DiskPdfFile(p))

    if not to_ingest:
        return {"added": 0, "total": stats().get("chunks", 0), "skipped": len(skipped), "files": skipped, "errors": []}

    result = ingest_pdfs(to_ingest, product_tag="Acme")
    result["skipped"] = len(skipped)
    return result


def evaluate_retrieval(k: int = 3) -> dict[str, Any]:
    """Evaluate retrieval accuracy on ground-truth evaluation dataset."""
    if not EVAL_PATH.exists():
        return {
            "total": 0,
            "hit_1": 0,
            "hit_3": 0,
            "hit_1_rate": 0.0,
            "hit_3_rate": 0.0,
            "misses": [],
            "items": [],
        }

    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    hit1 = 0
    hit3 = 0
    misses = []
    items_out = []

    for item in eval_set:
        q = item["question"]
        exp_doc = item["expected_doc"]
        hits = retrieve(q, k=k)
        retrieved_docs = [h["doc_name"] for h in hits]

        is_hit1 = bool(retrieved_docs and retrieved_docs[0] == exp_doc)
        is_hit3 = bool(exp_doc in retrieved_docs)

        if is_hit1:
            hit1 += 1
        if is_hit3:
            hit3 += 1
        else:
            misses.append({
                "id": item.get("id", ""),
                "question": q,
                "expected_doc": exp_doc,
                "expected_page": item.get("expected_page", 1),
                "retrieved": ", ".join(retrieved_docs) if retrieved_docs else "None",
            })

        items_out.append({
            "question": q,
            "expected_doc": exp_doc,
            "top_doc": retrieved_docs[0] if retrieved_docs else "None",
            "top_score": hits[0]["score"] if hits else 0.0,
            "hit_1": is_hit1,
            "hit_3": is_hit3,
        })

    total = len(eval_set)
    return {
        "total": total,
        "hit_1": hit1,
        "hit_3": hit3,
        "hit_1_rate": round(hit1 / total, 4) if total > 0 else 0.0,
        "hit_3_rate": round(hit3 / total, 4) if total > 0 else 0.0,
        "misses": misses,
        "items": items_out,
    }


def clear() -> None:
    """Wipe the support_kb vector collection and product map."""
    client = get_chroma_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if KB_PRODUCT_MAP_PATH.exists():
        try:
            KB_PRODUCT_MAP_PATH.unlink()
        except OSError:
            pass

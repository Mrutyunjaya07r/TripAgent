
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

# =====================================
# 1. CONFIGURATION
# =====================================

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY is missing from .env")

pc = Pinecone(api_key=PINECONE_API_KEY)

DENSE_INDEX = os.getenv(
    "PINECONE_DENSE_INDEX",
    "tripmate-dense"
)

SPARSE_INDEX = os.getenv(
    "PINECONE_SPARSE_INDEX",
    "tripmate-sparse"
)

NAMESPACE = os.getenv(
    "PINECONE_NAMESPACE",
    "travel-docs"
)

# Connect to existing Pinecone indexes
dense_index = pc.Index(DENSE_INDEX)
sparse_index = pc.Index(SPARSE_INDEX)

# Text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)


# =====================================
# 2. PDF LOADING
# =====================================

def load_pdf(file_path):

    reader = PdfReader(str(file_path))

    text = ""

    for page in reader.pages:

        page_text = page.extract_text() or ""

        text += page_text + "\n"

    return text


# =====================================
# 3. TEXT CHUNKING
# =====================================

def chunk_text(text):

    if not text or not text.strip():
        return []

    return splitter.split_text(text)


# =====================================
# 4. DOCUMENT INGESTION
# =====================================

def ingest_document(file_path, source_name=None):

    file_path = Path(file_path)

    if not file_path.exists():
        raise ValueError("Uploaded file does not exist.")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    # Preserve the original uploaded filename as metadata.
    source_name = source_name or file_path.name

    # Extract PDF text
    text = load_pdf(file_path)

    if not text.strip():
        raise ValueError(
            "No readable text found in the uploaded PDF."
        )

    # Split text
    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No chunks generated from PDF.")

    # Generate a unique ID for this upload.
    # This avoids collisions between different documents.
    document_id = uuid.uuid4().hex

    records = []

    for i, chunk in enumerate(chunks):

        records.append({
            "_id": f"{document_id}-{i}",
            "chunk_text": chunk,
            "source": source_name,
            "document_id": document_id
        })

    # =================================
    # Dense index upsert
    # =================================

    for i in range(0, len(records), 96):

        batch = records[i:i + 96]

        dense_index.upsert_records(
            namespace=NAMESPACE,
            records=batch
        )

    # =================================
    # Sparse index upsert
    # =================================

    for i in range(0, len(records), 96):

        batch = records[i:i + 96]

        sparse_index.upsert_records(
            namespace=NAMESPACE,
            records=batch
        )

    print(
        f"Successfully indexed {len(chunks)} chunks "
        f"from {source_name}"
    )

    # IMPORTANT: Return ingestion details to FastAPI.
    return {
        "document": source_name,
        "document_id": document_id,
        "chunks_indexed": len(chunks)
    }


# =====================================
# 5. HYBRID RETRIEVAL
# =====================================

def hybrid_search(query, top_k=20):

    # Dense retrieval
    dense_results = dense_index.search(
        namespace=NAMESPACE,
        query={
            "inputs": {
                "text": query
            },
            "top_k": top_k
        }
    )

    # Sparse retrieval
    sparse_results = sparse_index.search(
        namespace=NAMESPACE,
        query={
            "inputs": {
                "text": query
            },
            "top_k": top_k
        }
    )

    dense_hits = dense_results["result"]["hits"]
    sparse_hits = sparse_results["result"]["hits"]

    # Reciprocal Rank Fusion
    scores = {}
    documents = {}

    for results in [dense_hits, sparse_hits]:

        for rank, hit in enumerate(results, start=1):

            doc_id = hit["_id"]

            # RRF score
            scores[doc_id] = scores.get(doc_id, 0) + (
                1 / (60 + rank)
            )

            # Pinecone integrated embedding results
            # contain metadata inside the fields dictionary.
            fields = hit.get("fields", {})

            documents[doc_id] = {
                "_id": doc_id,
                "chunk_text": fields.get("chunk_text", ""),
                "source": fields.get("source", "Unknown"),
                "document_id": fields.get("document_id", "")
            }

    # Sort using RRF scores
    ranked_docs = sorted(
        documents.values(),
        key=lambda doc: scores[doc["_id"]],
        reverse=True
    )

    # Remove records without text
    ranked_docs = [
        doc for doc in ranked_docs
        if doc["chunk_text"].strip()
    ]

    return ranked_docs[:top_k]


# =====================================
# 6. RERANKING
# =====================================

def rerank_documents(query, documents, top_k=5):

    if not documents:
        return []

    reranked = pc.inference.rerank(
        model="bge-reranker-v2-m3",
        query=query,
        documents=documents,
        rank_fields=["chunk_text"],
        top_n=min(top_k, len(documents))
    )

    results = []

    for result in reranked.data:

        results.append(
            documents[result.index]
        )

    return results


# =====================================
# 7. FINAL RETRIEVAL
# =====================================

def retrieve(query):

    # Retrieve candidates from dense and sparse indexes.
    documents = hybrid_search(
        query,
        top_k=20
    )

    if not documents:
        return []

    # Rerank candidates
    results = rerank_documents(
        query=query,
        documents=documents,
        top_k=5
    )

    return results

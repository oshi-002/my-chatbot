# ============================================================
#  rag.py — the "Knowledge base" for the chatbot (RAG)
#
#  RAG = Retrieval-Augmented Generation:
#    1. INDEXING  (once per document)
#         read file -> split into chunks -> embed -> store in ChromaDB
#    2. RETRIEVAL (every question)
#         embed question -> find the closest chunks -> give them to Gemini
#
#  This file only does the "find the right pages" part.
#  app.py sends what we find to Gemini to write the answer.
# ============================================================

import io
import os
import re
import chromadb                  # the vector database
from pypdf import PdfReader      # reads PDF files
from docx import Document        # reads Word (.docx) files

# --- Settings you can play with ------------------------------
KNOWLEDGE_DIR = "knowledge"      # your documents live here
DB_DIR = "knowledge_db"          # ChromaDB saves its data here
COLLECTION_NAME = "my_documents" # the "bookshelf" inside ChromaDB

CHUNK_SIZE = 1000                # max characters per chunk (~150-200 words)
CHUNK_OVERLAP = 200              # characters repeated between neighbouring chunks
TOP_K = 4                        # how many chunks to fetch per question

SUPPORTED = (".pdf", ".docx", ".txt", ".md")

os.makedirs(KNOWLEDGE_DIR, exist_ok=True)


# ------------------------------------------------------------
#  Connect to ChromaDB
# ------------------------------------------------------------
def get_collection(name=COLLECTION_NAME):
    """Open (or create) a collection. Each user gets their own `name`,
    so one person's documents are never searched for someone else.

    PersistentClient saves everything to the DB_DIR folder, so the
    knowledge base survives restarts. We don't pass an embedding model,
    so Chroma uses its free built-in one (all-MiniLM-L6-v2), which runs
    on your laptop. It downloads once (~80 MB) the first time it's used.
    """
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(name=name)


# ------------------------------------------------------------
#  Step 1: LOAD — turn a file into plain text
# ------------------------------------------------------------
def read_file(filename, data):
    """Return a list of (page_number, text).

    PDFs are read page by page so we can say "page 4" in citations.
    Other files don't have pages, so their page number is 0.
    """
    lower = filename.lower()

    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]

    if lower.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        pieces = [p.text for p in doc.paragraphs if p.text.strip()]
        # Text inside tables isn't part of doc.paragraphs, so read tables too
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    pieces.append(" | ".join(dict.fromkeys(cells)))   # skip merged-cell repeats
        return [(0, "\n\n".join(pieces))]

    if lower.endswith((".txt", ".md")):
        return [(0, data.decode("utf-8", errors="ignore"))]

    raise ValueError(f"Unsupported file type: {filename}")


# ------------------------------------------------------------
#  Step 2: CHUNK — split long text into small, overlapping pieces
# ------------------------------------------------------------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into chunks of about `size` characters.

    We try to break at paragraph or sentence boundaries so a chunk
    doesn't stop in the middle of a sentence. Each new chunk starts
    `overlap` characters before the previous one ended, so an idea
    cut at a boundary still appears whole in at least one chunk.
    """
    text = re.sub(r"[ \t]+", " ", text).strip()   # tidy extra spaces
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))

        # Not at the end yet? Move `end` back to a nicer break point.
        if end < len(text):
            window = text[start:end]
            for separator in ("\n\n", "\n", ". "):
                cut = window.rfind(separator)
                if cut > size // 2:            # only if it isn't too early
                    end = start + cut + len(separator)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)   # step forward, keeping some overlap

    return chunks


# ------------------------------------------------------------
#  Steps 3 + 4: EMBED + STORE — add a document to ChromaDB
# ------------------------------------------------------------
def add_document(collection, filename, data):
    """Index one file. Returns how many chunks were stored."""
    remove_document(collection, filename)   # re-adding a file replaces the old version

    ids, documents, metadatas = [], [], []
    for page, page_text in read_file(filename, data):
        for n, chunk in enumerate(chunk_text(page_text)):
            ids.append(f"{filename}::p{page}::c{n}")                  # unique name per chunk
            documents.append(chunk)                                   # the text itself
            metadatas.append({"source": filename, "page": page})      # labels for citations

    if not documents:
        raise ValueError(
            f"No text found in {filename}. "
            "If it's a scanned PDF, it contains pictures of text, which need OCR."
        )

    # Add in small batches. Chroma creates the embeddings automatically here.
    batch = 100
    for i in range(0, len(documents), batch):
        collection.add(
            ids=ids[i:i + batch],
            documents=documents[i:i + batch],
            metadatas=metadatas[i:i + batch],
        )
    return len(documents)


def index_folder(collection, folder=KNOWLEDGE_DIR):
    """Index every supported file inside a knowledge folder."""
    results = {}
    os.makedirs(folder, exist_ok=True)
    for filename in sorted(os.listdir(folder)):
        if filename.lower().endswith(SUPPORTED):
            with open(os.path.join(folder, filename), "rb") as f:
                results[filename] = add_document(collection, filename, f.read())
    return results


def remove_document(collection, filename):
    """Delete all chunks that came from this file."""
    collection.delete(where={"source": filename})


def list_documents(collection):
    """Return {filename: number_of_chunks} for everything indexed."""
    counts = {}
    for meta in collection.get(include=["metadatas"])["metadatas"]:
        counts[meta["source"]] = counts.get(meta["source"], 0) + 1
    return dict(sorted(counts.items()))


# ------------------------------------------------------------
#  Step 5: RETRIEVE — find the chunks closest to a question
# ------------------------------------------------------------
def search(collection, question, k=TOP_K):
    """Return the k most relevant chunks as a list of dicts."""
    total = collection.count()
    if total == 0 or not question.strip():
        return []

    result = collection.query(
        query_texts=[question],          # Chroma embeds the question for us
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
    )
    # Chroma returns one list per question; we asked one question, so take [0]
    return [
        {
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(distance, 3),   # smaller = more similar
        }
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


# ------------------------------------------------------------
#  Step 6: AUGMENT — turn the chunks into text for the prompt
# ------------------------------------------------------------
def label(hit):
    """A short citation like 'hr_policy.pdf, page 4'."""
    return f"{hit['source']}, page {hit['page']}" if hit["page"] else hit["source"]


def build_context(hits):
    """Format the retrieved chunks so Gemini can read and cite them."""
    blocks = [f"[Source {i}: {label(h)}]\n{h['text']}" for i, h in enumerate(hits, 1)]
    return (
        "Use the following excerpts from the user's documents to answer the "
        "question after them. Answer only from these excerpts. If the answer "
        "is not in them, say you couldn't find it in the documents. Mention "
        "which document the answer came from.\n\n"
        + "\n\n".join(blocks)
    )
"""
RAG Loader — Kaggle Dataset → FAISS Vector Index
=================================================
This converts the Kaggle Q&A JSON into a searchable vector knowledge base.
The agent calls search_knowledge_base(query) to get rich answers
about any scheme — its purpose, eligibility, process, benefits.

HOW IT WORKS
------------
1. Load JSON  →  extract Q&A pairs
2. Embed each Q&A with sentence-transformers (free, local, no API needed)
3. Store in FAISS index (fast vector search)
4. At query time: embed query → find top-K similar Q&As → return answers

INSTALL DEPENDENCIES
--------------------
pip install sentence-transformers faiss-cpu numpy

If faiss-cpu fails on your machine:
    pip install faiss-gpu          (if you have a GPU)
    OR just use pip install faiss-cpu --no-cache-dir
"""

import json
import os
import pickle
import numpy as np

# ── Constants ──────────────────────────────────────────────────────────────────

DATASET_PATH  = "indian_government_schemes_dataset_english_and_hindi.json"
INDEX_PATH    = "scheme_faiss.index"          # saved FAISS index
METADATA_PATH = "scheme_metadata.pkl"         # saved record metadata
EMBED_MODEL   = "all-MiniLM-L6-v2"           # 80 MB, fast, good quality
TOP_K         = 4                             # how many results to return


# ── Lazy-loaded globals (loaded once, reused) ──────────────────────────────────

_index    = None
_metadata = None
_embedder = None


# ── Step 1: Load & Process Dataset ────────────────────────────────────────────

def load_dataset(path: str) -> list:
    """
    Load the JSON file and return cleaned list of records.
    Each record has: text_to_embed, scheme_name, category,
                     answer_english, answer_hindi, official_website,
                     target_beneficiary, launched_year
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    for item in raw:
        scheme   = item.get("scheme_name", "").strip()
        q_en     = item.get("question_english", "").strip()
        a_en     = item.get("answer_english", "").strip()
        a_hi     = item.get("answer", "").strip()
        category = item.get("category", "").strip()
        website  = item.get("official_website", "").strip()
        target   = item.get("target_beneficiary", "").strip()
        year     = item.get("launched_year", "")

        # Skip records with no useful content
        if not scheme or not q_en:
            continue

        # The text we embed = scheme name + question + partial answer
        # This makes semantic search much more accurate
        text_to_embed = (
            f"Scheme: {scheme}. "
            f"Category: {category}. "
            f"For: {target}. "
            f"Question: {q_en} "
            f"Answer: {a_en[:300]}"   # first 300 chars for embedding context
        ).strip()

        records.append({
            "text_to_embed":     text_to_embed,
            "scheme_name":       scheme,
            "category":          category,
            "question_english":  q_en,
            "answer_english":    a_en,
            "answer_hindi":      a_hi,
            "official_website":  website,
            "target_beneficiary": target,
            "launched_year":     year,
        })

    print(f"[RAG] Loaded {len(records)} records from dataset")
    return records


# ── Step 2: Build FAISS Index ──────────────────────────────────────────────────

def build_index(dataset_path: str = DATASET_PATH,
                index_path:   str = INDEX_PATH,
                meta_path:    str = METADATA_PATH):
    """
    Build and save the FAISS index from the JSON dataset.
    Run this ONCE. It creates two files:
      - scheme_faiss.index    (the vector index)
      - scheme_metadata.pkl   (the original text/metadata)

    Takes ~2-5 minutes on CPU for 3473 records.
    """
    import faiss
    from sentence_transformers import SentenceTransformer

    print("[RAG] Building index — this runs once and saves to disk...")

    # Load records
    records = load_dataset(dataset_path)

    # Load embedding model
    print(f"[RAG] Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    # Embed all texts (batch for speed)
    texts = [r["text_to_embed"] for r in records]
    print(f"[RAG] Embedding {len(texts)} records (may take 2-5 min on CPU)...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True   # important for cosine similarity
    )

    # Build FAISS index (cosine similarity via inner product on normalised vectors)
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # IP = Inner Product (cosine after normalise)
    index.add(embeddings.astype(np.float32))

    # Save index and metadata
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(records, f)

    print(f"[RAG] Index saved → {index_path}")
    print(f"[RAG] Metadata saved → {meta_path}")
    print(f"[RAG] Total vectors indexed: {index.ntotal}")
    return index, records


# ── Step 3: Load Index (fast, from disk) ──────────────────────────────────────

def load_index(index_path: str = INDEX_PATH,
               meta_path:  str = METADATA_PATH):
    """
    Load the pre-built FAISS index from disk.
    This is fast (< 1 second) unlike build_index.
    """
    import faiss
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    print(f"[RAG] Index loaded — {index.ntotal} vectors ready")
    return index, metadata


# ── Step 4: Search ─────────────────────────────────────────────────────────────

def search_knowledge_base(query: str, top_k: int = TOP_K) -> dict:
    """
    Main search function called by the agent tool.

    Takes a natural language query about any scheme and returns
    the most relevant Q&A entries from the Kaggle dataset.

    Example queries:
      "What documents are needed for PM Kisan?"
      "How does Ayushman Bharat work?"
      "Benefits of Mudra Yojana for small businesses"
    """
    global _index, _metadata, _embedder

    # ── Lazy load on first call ───────────────────────────────────
    if _index is None:
        if not os.path.exists(INDEX_PATH) or not os.path.exists(METADATA_PATH):
            print("[RAG] Index not found — building now...")
            _index, _metadata = build_index()
        else:
            _index, _metadata = load_index()

    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
        print("[RAG] Embedder ready")

    # ── Embed query ───────────────────────────────────────────────
    query_vec = _embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype(np.float32)

    # ── Search FAISS ──────────────────────────────────────────────
    scores, indices = _index.search(query_vec, top_k)

    # ── Build result ──────────────────────────────────────────────
    results = []
    seen_schemes = set()   # deduplicate by scheme name

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        record = _metadata[idx]
        sname  = record["scheme_name"]

        # Return at most 2 results per scheme to keep response diverse
        if seen_schemes.count(sname) >= 2 if hasattr(seen_schemes,'count') else False:
            continue

        seen_schemes.add(sname)
        results.append({
            "scheme_name":        sname,
            "category":           record["category"],
            "target_beneficiary": record["target_beneficiary"],
            "question":           record["question_english"],
            "answer":             record["answer_english"][:800],  # truncate for agent context
            "official_website":   record["official_website"],
            "launched_year":      record["launched_year"],
            "relevance_score":    round(float(score), 3)
        })

    return {
        "query":   query,
        "found":   len(results),
        "results": results
    }


# ── Utility: get all unique scheme names ──────────────────────────────────────

def get_all_scheme_names(dataset_path: str = DATASET_PATH) -> list:
    """Helper to list all unique scheme names in the dataset."""
    with open(dataset_path) as f:
        data = json.load(f)
    return sorted(set(d.get("scheme_name", "") for d in data if d.get("scheme_name")))


# ── CLI: Run this file directly to build the index ────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "build":
        # python rag_loader.py build
        print("Building FAISS index from dataset...")
        build_index()
        print("Done! Run your agent now.")

    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        # python rag_loader.py test
        test_queries = [
            "documents required for PM Kisan",
            "how to apply for Ayushman Bharat",
            "benefits of Mudra Yojana for small business",
            "scholarship for SC ST students",
        ]
        print("Testing search...")
        for q in test_queries:
            result = search_knowledge_base(q, top_k=2)
            print(f"\nQuery: {q}")
            for r in result["results"]:
                print(f"  → {r['scheme_name']} (score: {r['relevance_score']})")
                print(f"     Q: {r['question'][:80]}...")

    else:
        print("Usage:")
        print("  python rag_loader.py build   — build the FAISS index (run once)")
        print("  python rag_loader.py test    — test search queries")
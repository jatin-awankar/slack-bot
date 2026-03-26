import os
import time
import urllib.parse
import json
from dotenv import load_dotenv
from pathlib import Path

import psycopg2
from google import genai
from google.genai import types

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
DB_PASSWORD    = os.getenv("DB_PASSWORD")
PROJECT_ID     = "jgpgarwfukealvhwwesx"
REGION         = "ap-northeast-1"

DOCS_DIR       = "./docs"
CHUNK_SIZE     = 400        # words per chunk — smaller = more precise retrieval
CHUNK_OVERLAP  = 50         # words of overlap between chunks
BATCH_SIZE     = 5          # embed N chunks per API call
SLEEP_BETWEEN  = 2.0        # seconds to wait between each batch
MAX_RETRIES    = 5          # retries on 429

# ── Build DB URL ───────────────────────────────────────────────────────────
encoded_pw = urllib.parse.quote_plus(DB_PASSWORD) if DB_PASSWORD else ""
user   = f"postgres.{PROJECT_ID}"
host   = f"aws-1-{REGION}.pooler.supabase.com"
db_url = f"postgresql://{user}:{encoded_pw}@{host}:6543/postgres"

# ── Gemini client ──────────────────────────────────────────────────────────
client = genai.Client(api_key=GEMINI_API_KEY)

# ── Step 1: Read all files from ./docs ────────────────────────────────────
def read_docs(folder: str) -> list[dict]:
    """Returns list of {text, filename} for every .pdf and .txt in folder."""
    results = []
    for path in Path(folder).iterdir():
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(path))
                text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                )
                results.append({"text": text, "filename": path.name})
                print(f"  Read PDF: {path.name} ({len(reader.pages)} pages)")
            except Exception as e:
                print(f"  Could not read {path.name}: {e}")

        elif path.suffix.lower() in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            results.append({"text": text, "filename": path.name})
            print(f"  Read text file: {path.name}")

    return results

# ── Step 2: Split text into overlapping word chunks ────────────────────────
def chunk_text(text: str, filename: str) -> list[dict]:
    words  = text.split()
    chunks = []
    start  = 0
    i      = 0
    while start < len(words):
        end   = min(start + CHUNK_SIZE, len(words))
        chunk = " ".join(words[start:end])
        chunks.append({
            "text":     chunk,
            "metadata": {"file_name": filename, "chunk_index": i}
        })
        i     += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

# ── Step 3: Embed a batch of texts with retry on 429 ──────────────────────
def embed_batch(texts: list[str]) -> list[list[float]]:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=768,
                )
            )
            return [e.values for e in response.embeddings]

        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 15 * attempt   # 15s, 30s, 45s, 60s, 75s
                print(f"  Rate limit hit — waiting {wait}s (attempt {attempt}/{MAX_RETRIES})...")
                time.sleep(wait)
            else:
                raise   # not a rate-limit error — crash immediately
    raise RuntimeError("Exceeded max retries on rate limit.")

# ── Step 4: Insert chunks + embeddings into Supabase directly ─────────────
def insert_chunks(conn, chunks: list[dict], embeddings: list[list[float]]):
    with conn.cursor() as cur:
        for chunk, emb in zip(chunks, embeddings):
            cur.execute(
                """
                INSERT INTO documents (content, metadata, embedding)
                VALUES (%s, %s, %s)
                """,
                (
                    chunk["text"],
                    json.dumps(chunk["metadata"]),
                    json.dumps(emb),
                )
            )
    conn.commit()

# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("\nConnecting to Supabase...")
    conn = psycopg2.connect(db_url)
    print("Connected.")

    print(f"\nReading docs from {DOCS_DIR}...")
    docs = read_docs(DOCS_DIR)
    if not docs:
        print("No .pdf or .txt files found in ./docs — add your files and retry.")
        return

    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"], doc["filename"])
        all_chunks.extend(chunks)
        print(f"  {doc['filename']} → {len(chunks)} chunks")

    total  = len(all_chunks)
    print(f"\nTotal chunks to embed: {total}")
    print(f"Batch size: {BATCH_SIZE} | Sleep between batches: {SLEEP_BETWEEN}s")
    print(f"Estimated time: ~{int((total / BATCH_SIZE) * SLEEP_BETWEEN / 60) + 1} min\n")

    embedded = 0
    for i in range(0, total, BATCH_SIZE):
        batch   = all_chunks[i : i + BATCH_SIZE]
        texts   = [c["text"] for c in batch]

        print(f"  Embedding chunks {i+1}–{min(i+BATCH_SIZE, total)} of {total}...", end=" ")
        vectors = embed_batch(texts)
        insert_chunks(conn, batch, vectors)
        embedded += len(batch)
        print(f"saved. ({embedded}/{total})")

        time.sleep(SLEEP_BETWEEN)   # polite pause — avoids rate limits entirely

    conn.close()
    print(f"\nIngestion complete — {embedded} chunks stored in Supabase.")

if __name__ == "__main__":
    main()
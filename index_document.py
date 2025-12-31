import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple
from dotenv import load_dotenv
load_dotenv()

import pdfplumber
from docx import Document

import psycopg2
from psycopg2.extras import execute_batch

from google import genai


# ----------------------------
# Text extraction
# ----------------------------
def extract_text_from_docx(path: Path) -> str:
    """
    Extracts plain text from a .docx file.

    Args:
        path: Path object pointing to a .docx file.

    Returns:
        A single string containing the full document text.
        Paragraphs are separated by two newlines ("\n\n").
    """
    doc = Document(str(path))
    parts = []
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if t:
            parts.append(t)
    return "\n\n".join(parts).strip()


def extract_text_from_pdf(path: Path) -> str:
    """
    Extracts plain text from a PDF file (page by page).

    Args:
        path: Path object pointing to a .pdf file.

    Returns:
        A single string containing the PDF text.
        Pages are separated by two newlines ("\n\n").
    """
    parts = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            t = (page.extract_text() or "").strip()
            if t:
                parts.append(t)
    return "\n\n".join(parts).strip()


def extract_text(file_path: Path) -> str:
    """
    dispatcher that extracts text based on file extension.

    Args:
        file_path: Path object to the input file.

    Returns:
        Extracted document text as a string.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".docx":
        return extract_text_from_docx(file_path)
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    raise ValueError("Unsupported file type. Please provide a .docx or .pdf file.")


# ----------------------------
# Packing / chunking helpers
# ----------------------------
def _pack_units(units: List[str], max_chars: int, separator: str = " ") -> List[str]:
    """
    Packs a list of small text units into chunk strings up to max_chars.

    Args:
        units: List of text units (already split at sentence/paragraph level, etc.).
        max_chars: Max allowed length (character count) per chunk.
        separator: What to place between units when joining them.

    Returns:
        List of chunk strings, each smaller than max_chars.

    Raises:
        ValueError: If max_chars <= 0.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")

    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0

    for u in units:
        u = u.strip()
        if not u:
            continue

        sep_len = len(separator) if cur else 0
        proposed_len = cur_len + sep_len + len(u)

        if proposed_len <= max_chars:
            cur.append(u)
            cur_len = proposed_len
        else:
            if cur:
                chunks.append(separator.join(cur).strip())
            cur = [u]
            cur_len = len(u)

    if cur:
        chunks.append(separator.join(cur).strip())

    return chunks


_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
"""
Regex used for sentence splitting.

Meaning:
- Split where there is whitespace AFTER a '.', '!' or '?'
"""


def chunk_fixed_size_with_overlap(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Splits text into fixed-size character chunks with overlap.

    What it does:
    - Takes a sliding window over the raw string
    - Each chunk is chunk_size characters long
    - The next chunk starts (chunk_size - overlap) characters after the last start

    Example:
        chunk_size=100, overlap=20
        chunk 1: [0:100]
        chunk 2: [80:180]
        chunk 3: [160:260]
        ...

    Args:
        text: Input text to chunk.
        chunk_size: Size of each chunk in characters.
        overlap: Number of characters to repeat between consecutive chunks.

    Returns:
        List of chunk strings.

    Raises:
        ValueError:
            - if chunk_size <= 0
            - if overlap < 0
            - if overlap >= chunk_size
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap

    return chunks


def chunk_sentence_based(text: str, max_chars: int) -> List[str]:
    """
    Splits text into sentences, then packs those sentences into chunks up to max_chars.

    What it does:
    - Normalizes whitespace (collapses multiple spaces/newlines into single spaces)
    - Splits into sentences using a simple regex (., !, ?)
    - Uses _pack_units() to group sentences into chunks <= max_chars

    Args:
        text: Input text.
        max_chars: Max characters per chunk when packing sentences.

    Returns:
        List of sentence-packed chunk strings.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(text) if s.strip()]
    return _pack_units(sentences, max_chars=max_chars, separator=" ")


def chunk_paragraph_based(text: str, max_chars: int) -> List[str]:
    """
    Splits text into paragraphs, then packs them into chunks up to max_chars.

    What it does:
    - Splits on blank lines to detect paragraphs
    - Normalizes whitespace inside each paragraph
    - If a paragraph is longer than max_chars, it hard-splits it into pieces
      (so you never end up with a single massive chunk)
    - Finally, it uses _pack_units() to pack paragraphs/pieces together into final chunks
      using double-newline separators

    Args:
        text: Input text.
        max_chars: Max characters per chunk.

    Returns:
        List of paragraph-based chunk strings.
    """
    raw = text.strip()
    if not raw:
        return []

    paragraphs = re.split(r"\n\s*\n+", raw)
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in paragraphs if p.strip()]

    chunks: List[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            # hard split oversized paragraph into max_chars pieces
            for i in range(0, len(p), max_chars):
                part = p[i:i + max_chars].strip()
                if part:
                    chunks.append(part)

    # Now pack smaller units (including the hard-split parts) into final chunks
    return _pack_units(chunks, max_chars=max_chars, separator="\n\n")


# ----------------------------
# Gemini embeddings
# ----------------------------
def embed_chunks_gemini(
    chunks: List[str],
    model: str = "gemini-embedding-001",
    batch_size: int = 64,
) -> List[List[float]]:
    """
    Sends text chunks to the Gemini embeddings API and returns vectors.

    Args:
        chunks: List of chunk strings to embed.
        model: Gemini embedding model name (default: gemini-embedding-001).
        batch_size: How many chunks to send per API call.

    Returns:
        A list of embedding vectors (each vector is a list[float]).
        The i-th vector corresponds to the i-th chunk.

    Raises:
        EnvironmentError: If GOOGLE_API_KEY is missing.
        RuntimeError:
            - If the API returns no embeddings
            - If the response format is missing expected fields
            - If the number of vectors doesn't match the number of chunks
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Missing GOOGLE_API_KEY environment variable.")

    client = genai.Client(api_key=api_key)

    vectors: List[List[float]] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        result = client.models.embed_content(model=model, contents=batch)

        embs = getattr(result, "embeddings", None)
        if embs is None and isinstance(result, dict):
            embs = result.get("embeddings")

        if not embs:
            raise RuntimeError("Embedding API returned no embeddings.")

        for e in embs:
            values = getattr(e, "values", None)
            if values is None and isinstance(e, dict):
                values = e.get("values")
            if values is None:
                raise RuntimeError("Could not read embedding vector values from response.")
            vectors.append([float(x) for x in values])

    if len(vectors) != len(chunks):
        raise RuntimeError(f"Embedding count mismatch: {len(vectors)} vectors for {len(chunks)} chunks.")
    return vectors


# ----------------------------
# PostgreSQL persistence (psycopg2)
# ----------------------------
RESET_SCHEMA_SQL = """
DROP TABLE IF EXISTS embedded_chunks;

CREATE TABLE embedded_chunks (
    id uuid PRIMARY KEY,
    file_name text NOT NULL,
    split_strategy text NOT NULL,
    created_at timestamptz NOT NULL,
    chunk_text text NOT NULL,
    embedding double precision[] NOT NULL
);

CREATE INDEX IF NOT EXISTS embedded_chunks_file_name_idx ON embedded_chunks (file_name);
"""
"""
SQL script that resets the embedded_chunks table.

What it does:
- Drops embedded_chunks if it exists
- Recreates it with the expected columns
- Adds an index on file_name for faster filtering by document
"""


def get_database_url() -> str:
    """
    Gets the PostgreSQL connection URL

    What it does:
    - First tries DATABASE_URL from environment variables
    - If not found, prompts the user to type it in

    Returns:
        A cleaned (stripped) PostgreSQL DATABASE_URL.

    Raises:
        EnvironmentError: If DATABASE_URL is not set and user enters nothing.
    """
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url.strip()
    url = input("Enter PostgreSQL DATABASE_URL (postgresql://user:pass@host:5432/db): ").strip()
    if not url:
        raise EnvironmentError("DATABASE_URL not provided (and not set in environment).")
    return url


def reset_pg_schema(conn) -> None:
    """
    Drops and recreates the embedded_chunks table.

    What it does:
    - Executes RESET_SCHEMA_SQL using the provided psycopg2 connection
    - Commits the transaction

    Args:
        conn: An open psycopg2 connection.

    Returns:
        None
    """
    with conn.cursor() as cur:
        cur.execute(RESET_SCHEMA_SQL)
    conn.commit()


def insert_rows_pg(conn, rows: List[Tuple[str, str, str, str, str, List[float]]]) -> None:
    """
    Bulk inserts embedded chunk rows into PostgreSQL.

    Expected row format:
        (id, file_name, split_strategy, created_at, chunk_text, embedding)

    What it does:
    - Uses psycopg2 execute_batch() for efficient bulk inserts
    - Commits after inserting

    Args:
        conn: An open psycopg2 connection.
        rows: List of tuples matching the table columns.

    Returns:
        None
    """
    sql = """
    INSERT INTO embedded_chunks
      (id, file_name, split_strategy, created_at, chunk_text, embedding)
    VALUES
      (%s, %s, %s, %s, %s, %s)
    """
    with conn.cursor() as cur:
        execute_batch(cur, sql, rows, page_size=500)
    conn.commit()


# ----------------------------
# CLI helpers
# ----------------------------
def prompt_choice(prompt: str, choices: List[str]) -> str:
    """
    Simple interactive menu prompt.

    What it does:
    - Prints the prompt + a numbered list of choices
    - Accepts either:
        - the number ("1", "2", ...)
        - the exact choice string (e.g. "sentence_based")
    - Keeps looping until the user enters something valid

    Args:
        prompt: Text shown to the user before the menu options.
        choices: List of valid choice strings.

    Returns:
        The selected choice string (one of the values from choices).
    """
    choice_map = {str(i + 1): c for i, c in enumerate(choices)}
    while True:
        print(prompt)
        for k, v in choice_map.items():
            print(f"  {k}) {v}")
        sel = input("> ").strip()
        if sel in choice_map:
            return choice_map[sel]
        if sel in choices:
            return sel
        print("Invalid selection. Try again.\n")


def prompt_int(prompt: str, min_value: int = 0) -> int:
    """
    Prompts the user for an integer (with validation).

    What it does:
    - Keeps asking until the user enters a valid integer >= min_value

    Args:
        prompt: Prompt text shown to the user.
        min_value: Smallest allowed integer (default: 0).

    Returns:
        The validated integer.
    """
    while True:
        raw = input(f"{prompt} ").strip()
        try:
            v = int(raw)
            if v < min_value:
                raise ValueError()
            return v
        except Exception:
            print(f"Please enter an integer >= {min_value}.\n")


def main():
    """
    Main CLI workflow: extract -> chunk -> embed -> store in PostgreSQL.

    High-level flow:
    1) Get DATABASE_URL (env or user input)
    2) Ask user for a .docx or .pdf path and validate it
    3) Ask user for chunking strategy + chunking parameters
    4) Extract raw text from the file
    5) Chunk the text according to the chosen strategy
    6) Embed each chunk using Gemini embeddings
    7) Build rows with metadata (id, filename, strategy, timestamp, text, vector)
    8) Connect to Postgres
       - reset the schema (drops + recreates table)
       - insert all rows
    9) Print success output
    """
    db_url = get_database_url()

    file_path_str = input("Enter path to a .docx or .pdf file: ").strip().strip('"')
    file_path = Path(file_path_str).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.suffix.lower() not in (".docx", ".pdf"):
        raise ValueError("Only .docx and .pdf are supported.")

    strategy = prompt_choice(
        "Choose chunk splitting strategy:",
        ["fixed_size_with_overlap", "sentence_based", "paragraph_based"],
    )

    split_strategy_label: str
    if strategy == "fixed_size_with_overlap":
        chunk_size = prompt_int("Chunk size (characters):", min_value=1)
        overlap = prompt_int("Overlap size (characters):", min_value=0)
        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size.")
        split_strategy_label = f"{strategy}(chunk_size={chunk_size},overlap={overlap})"
    else:
        max_chars = prompt_int("Max chunk size (characters) for packing:", min_value=100)
        split_strategy_label = f"{strategy}(max_chars={max_chars})"

    print("\nExtracting text...")
    original_text = extract_text(file_path)
    if not original_text:
        raise RuntimeError("No text extracted from the document.")

    print("Chunking text...")
    if strategy == "fixed_size_with_overlap":
        chunks = chunk_fixed_size_with_overlap(original_text, chunk_size, overlap)  # type: ignore[name-defined]
    elif strategy == "sentence_based":
        chunks = chunk_sentence_based(original_text, max_chars=max_chars)  # type: ignore[name-defined]
    else:
        chunks = chunk_paragraph_based(original_text, max_chars=max_chars)  # type: ignore[name-defined]

    if not chunks:
        raise RuntimeError("Chunking produced zero chunks.")
    print(f"Chunks produced: {len(chunks)}")

    print("\nEmbedding chunks with Gemini...")
    vectors = embed_chunks_gemini(chunks, model="gemini-embedding-001", batch_size=64)

    created_at = datetime.now(timezone.utc).isoformat()
    file_name = file_path.name

    rows = []
    for chunk, vec in zip(chunks, vectors):
        rows.append(
            (
                str(uuid.uuid4()),
                file_name,
                split_strategy_label,
                created_at,
                chunk,
                vec,
            )
        )

    print("\nConnecting to PostgreSQL and saving...")
    conn = psycopg2.connect(db_url)
    try:
        reset_pg_schema(conn)
        insert_rows_pg(conn, rows)
    finally:
        conn.close()

    print("\nDone.")
    print(f"Stored {len(rows)} rows into PostgreSQL table embedded_chunks.")


if __name__ == "__main__":
    main()

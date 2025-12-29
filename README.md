# Document Indexer (DOCX/PDF → Chunks → Gemini Embeddings → PostgreSQL)

A small CLI script that:

1. Prompts for a **DOCX/PDF file path**
2. Prompts for a **chunking strategy**
3. Extracts text from the file
4. Splits the text into chunks
5. Embeds each chunk using **Google Gemini Embeddings**
6. Stores the results in **PostgreSQL**

Important: On each run the script **drops and recreates** the `embedded_chunks` table (data from previous runs is deleted).

---

## Features

- **Supported inputs:** `.docx`, `.pdf`
- **Chunking strategies:**
  - `fixed_size_with_overlap` (character-based sliding window)
  - `sentence_based` (regex sentence split + packing)
  - `paragraph_based` (blank-line paragraph split + packing, with hard-split fallback for oversized paragraphs)
- **Embeddings:** `gemini-embedding-001`
- **Storage:** PostgreSQL via `psycopg2`
- **Config via `.env`:** `DATABASE_URL`, `GOOGLE_API_KEY`

---

## Requirements

- Python 3.10+ recommended (works on newer versions, but use a virtual environment)
- A running PostgreSQL instance (local or remote)
- A Google Gemini API key

---

## Installation

### 1) Create and activate a virtual environment (recommended)

From the project folder:

python -m pip install \
 python-dotenv \
 pdfplumber \
 python-docx \
 psycopg2-binary \
 google-genai

### Create a .env file in the same folder as the script:

GOOGLE_API_KEY=YOUR_GEMINI_API_KEY
DATABASE_URL=postgresql://USER:PASSWORD@HOST:PORT/DBNAME

### EXAMPLE RUN:

$ python3 index_document.py
Enter path to a .docx or .pdf file: /path/to/file/test.docx
Choose chunk splitting strategy:

1. fixed_size_with_overlap
2. sentence_based
3. paragraph_based
   > 3
   > Max chunk size (characters) for packing: 800

Extracting text...
Chunking text...
Chunks produced: 5

Embedding chunks with Gemini...

Connecting to PostgreSQL and saving...

Done.
Stored 5 rows into PostgreSQL table embedded_chunks.

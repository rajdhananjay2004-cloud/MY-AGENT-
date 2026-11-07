# Groq RAG Assistant

A command-line retrieval-augmented assistant. It searches your local documents,
selects relevant passages, and asks the Groq chat API to answer using those
passages with source citations.

## 1. Prepare the API key

The original attached source contained an API key. Revoke that key in Groq and
create a replacement. Do not put the replacement in source code or commit it.
Set it in PowerShell:

```powershell
$env:GROQ_API_KEY = "your-new-key"
```

## 2. Install and add documents

From this folder, install the PDF reader dependency:

```powershell
py -m pip install -r requirements.txt
```

Put your `.txt`, `.md`, `.csv`, and text-based `.pdf` files in the `knowledge`
folder. Scanned PDFs need OCR before their text can be retrieved.

## 3. Run

```powershell
py groq_agent.py
```

The assistant reports when it has no readable documents and when a question
doesn't match the knowledge base. It cites retrieved excerpts with labels such
as `[S1]`; each label includes the source filename in the context sent to the
model.

## Configuration

- `GROQ_API_KEY` (required): replacement Groq API key.
- `GROQ_MODEL` (optional): model name; defaults to `llama-3.3-70b-versatile`.
- `RAG_KNOWLEDGE_DIR` (optional): document folder; defaults to `knowledge`
  beside `groq_agent.py`.

Retrieval is local and keyword-based (BM25-style). Document contents are sent
to the Groq API only for passages retrieved for a question. The local knowledge
folder and indexes are not uploaded or persisted separately.

## Tests

```powershell
py -m unittest discover -s tests
```

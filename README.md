# PyLLM-PDFtoAnki

Extract text from PDF slide decks using PyMuPDF and generate Anki flashcards via a local Ollama LLM. Outputs Anki-importable TSV files with **Basic** (Q&A) and **Cloze** (fill-in-the-blank) cards, tagged by slide number.

## Setup

```bash
# Create & activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Make sure Ollama is running with your model pulled
ollama pull llama3.1
ollama serve
```

## Usage

### Single PDF

```bash
python pdf_to_anki.py lecture.pdf
```

Produces `lecture_basic.tsv` and `lecture_cloze.tsv` in the same directory as the PDF.

### Batch mode (entire folder)

```bash
python pdf_to_anki.py ./slides/ --batch
```

### Options

| Flag | Description | Default |
|---|---|---|
| `--batch` | Process all PDFs in the input folder | off |
| `--model NAME` | Ollama model to use | `llama3.1` |
| `-o, --output DIR` | Output directory for TSV files | same as input |
| `--host URL` | Ollama host URL | `http://localhost:11434` |
| `--notes-threshold N` | Fraction of page height (0–1); text below this is treated as speaker notes | `0.75` |

### Examples

```bash
# Use a different model
python pdf_to_anki.py exam_prep.pdf --model mistral

# Custom output directory
python pdf_to_anki.py lecture.pdf -o ./flashcards/

# Adjust the slide/notes split (bottom 30% = notes)
python pdf_to_anki.py lecture.pdf --notes-threshold 0.70
```

## Importing into Anki

1. Open Anki → **File → Import**
2. Select `*_basic.tsv` → set note type to **Basic**, field separator to **Tab**
3. Map columns: Field 1 → Front, Field 2 → Back, Field 3 → Tags
4. Repeat with `*_cloze.tsv` → set note type to **Cloze**
5. Map columns: Field 1 → Text, Field 2 → Extra, Field 3 → Tags

Cards will be tagged with `slide::1`, `slide::2`, etc. for easy filtering.

## How it works

1. **Extract** — PyMuPDF reads each PDF page and splits text blocks into slide content vs. speaker notes (using vertical position on the page).
2. **Generate** — Each page is sent to Ollama with a structured prompt requesting tab-separated flashcards (Basic + Cloze).
3. **Parse** — The LLM response is parsed line-by-line; malformed lines are skipped with a warning.
4. **Write** — Cards are written to two TSV files per PDF (one for Basic, one for Cloze) ready for Anki import.

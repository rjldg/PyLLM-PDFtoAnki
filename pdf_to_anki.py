#!/usr/bin/env python3
"""
pdf_to_anki.py — Extract text from PDF slide decks and generate Anki flashcards
using a local Ollama LLM. Outputs Anki-importable TSV files (Basic + Cloze).
"""

import argparse
import csv
import io
import os
import re
import sys
from pathlib import Path

import pymupdf
import ollama


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a flashcard generation assistant. You will receive text extracted from \
one or more presentation slides. Your job is to generate high-quality Anki \
flashcards that capture every technical definition, concept, and fact.

RULES:
1. Output ONLY tab-separated lines. No headers, no commentary, no markdown fences.
2. Each line has exactly four tab-separated fields: PageNum\tFront\tBack\tType
3. PageNum is the slide page number the card belongs to.
4. Type is either "Basic" or "Cloze".
5. For Basic cards: Front is a question, Back is the answer.
6. For Cloze cards: Front contains the full sentence with {{c1::hidden}} syntax. \
Back is left empty.
7. Maintain the order of the source material. Do NOT skip technical definitions.
8. If a slide contains no meaningful content (e.g. title-only or blank), \
output nothing for that slide.
9. Keep answers concise but complete.
10. Use <br> for line breaks within a field. Never use literal newlines inside a field.
"""

SLIDE_USER_PROMPT = """\
=== SLIDE CONTENT (Page {page}) ===
{slide_text}
"""

NOTES_USER_PROMPT = """\

=== SPEAKER NOTES (Page {page}) ===
Generate separate Basic flashcards from these notes. These are supplementary \
to the slide above.
{notes_text}
"""


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def extract_pages(pdf_path: str, notes_threshold: float = 0.75) -> list[dict]:
    """Extract text from each page, splitting slide content from bottom notes.

    Uses vertical position heuristic: text blocks whose top edge is in the
    bottom portion of the page (below ``notes_threshold`` fraction of page
    height) are treated as speaker notes.

    Args:
        pdf_path: Path to the PDF file.
        notes_threshold: Fraction of page height (0-1). Blocks starting below
            this line are classified as notes. Default 0.75 (bottom 25%).

    Returns:
        List of dicts with keys: page (1-indexed), slide_text, notes_text.
    """
    doc = pymupdf.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc, start=1):
        height = page.rect.height
        cutoff_y = height * notes_threshold

        blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)

        slide_lines = []
        notes_lines = []

        for block in blocks:
            # block_type 0 = text, 1 = image
            if block[6] != 0:
                continue
            text = block[4].strip()
            if not text:
                continue
            top_y = block[1]
            if top_y >= cutoff_y:
                notes_lines.append(text)
            else:
                slide_lines.append(text)

        pages.append({
            "page": page_num,
            "slide_text": "\n".join(slide_lines),
            "notes_text": "\n".join(notes_lines),
        })

    doc.close()
    return pages


# ---------------------------------------------------------------------------
# LLM card generation
# ---------------------------------------------------------------------------

def build_prompt(page_data: dict) -> str:
    """Build the user-message prompt for a single page."""
    prompt = SLIDE_USER_PROMPT.format(
        page=page_data["page"],
        slide_text=page_data["slide_text"] or "(empty slide)",
    )
    if page_data["notes_text"]:
        prompt += NOTES_USER_PROMPT.format(
            page=page_data["page"],
            notes_text=page_data["notes_text"],
        )
    return prompt


def build_batch_prompt(pages_batch: list[dict]) -> str:
    """Build a combined prompt for multiple pages."""
    parts = []
    for page_data in pages_batch:
        parts.append(build_prompt(page_data))
    return "\n".join(parts)


def generate_cards_for_batch(
    pages_batch: list[dict],
    model: str,
    host: str | None = None,
) -> str:
    """Call Ollama to generate flashcards for a batch of pages. Returns raw LLM text."""
    client_kwargs = {}
    if host:
        client_kwargs["host"] = host
    client = ollama.Client(**client_kwargs)

    user_prompt = build_batch_prompt(pages_batch)

    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.3},
    )
    return response["message"]["content"]


# ---------------------------------------------------------------------------
# Parsing LLM output
# ---------------------------------------------------------------------------

def parse_llm_output(raw: str, fallback_page: int | None = None) -> list[dict]:
    """Parse the raw LLM response into structured card dicts.

    Expects 4-column format: PageNum\tFront\tBack\tType
    Falls back to 3-column (Front\tBack\tType) using fallback_page.

    Returns:
        List of dicts with keys: front, back, card_type, tags.
    """
    cards = []

    # Strip markdown code fences if present
    cleaned = re.sub(r"```[a-zA-Z]*\n?", "", raw)
    cleaned = cleaned.strip()

    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue

        parts = line.split("\t")
        if len(parts) < 2:
            # Try pipe separator as fallback
            parts = [p.strip() for p in line.split("|") if p.strip()]
        if len(parts) < 2:
            continue

        # Detect 4-col (PageNum, Front, Back, Type) vs 3-col (Front, Back, Type)
        if len(parts) >= 4 and parts[0].isdigit():
            page_num = int(parts[0])
            front = parts[1].strip()
            back = parts[2].strip()
            card_type_raw = parts[3].strip()
        else:
            page_num = fallback_page or 0
            front = parts[0].strip()
            back = parts[1].strip() if len(parts) > 1 else ""
            card_type_raw = parts[2].strip() if len(parts) > 2 else ""

        # Determine card type
        if card_type_raw.lower() == "cloze" or "{{c" in front:
            card_type = "Cloze"
        else:
            card_type = "Basic"

        # Sanitize fields: replace literal tabs and newlines
        front = front.replace("\t", " ").replace("\n", "<br>")
        back = back.replace("\t", " ").replace("\n", "<br>")

        tag = f"slide::{page_num}"

        cards.append({
            "front": front,
            "back": back,
            "card_type": card_type,
            "tags": tag,
        })

    return cards


# ---------------------------------------------------------------------------
# TSV output
# ---------------------------------------------------------------------------

def write_anki_tsv(cards: list[dict], output_path: str, pdf_name: str) -> tuple[str, str]:
    """Write cards to two TSV files (Basic + Cloze), return their paths.

    Basic TSV columns: Front, Back, Tags
    Cloze TSV columns: Text, Extra, Tags
    No header row — Anki doesn't expect one.
    """
    basic_cards = [c for c in cards if c["card_type"] == "Basic"]
    cloze_cards = [c for c in cards if c["card_type"] == "Cloze"]

    stem = Path(pdf_name).stem
    basic_path = os.path.join(output_path, f"{stem}_basic.tsv")
    cloze_path = os.path.join(output_path, f"{stem}_cloze.tsv")

    files_written = []

    if basic_cards:
        with open(basic_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
            for card in basic_cards:
                writer.writerow([card["front"], card["back"], card["tags"]])
        files_written.append(basic_path)
        print(f"  -> {len(basic_cards)} Basic cards written to: {basic_path}")

    if cloze_cards:
        with open(cloze_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
            for card in cloze_cards:
                writer.writerow([card["front"], card["back"], card["tags"]])
        files_written.append(cloze_path)
        print(f"  -> {len(cloze_cards)} Cloze cards written to: {cloze_path}")

    if not files_written:
        print("  -> No cards generated.")

    return basic_path if basic_cards else "", cloze_path if cloze_cards else ""


# ---------------------------------------------------------------------------
# Processing pipeline
# ---------------------------------------------------------------------------

def process_pdf(
    pdf_path: str,
    output_dir: str,
    model: str,
    host: str | None,
    notes_threshold: float,
    batch_size: int = 5,
) -> None:
    """Full pipeline: extract → batch-generate → parse → write for one PDF."""
    pdf_name = os.path.basename(pdf_path)
    print(f"\nProcessing: {pdf_name}")

    pages = extract_pages(pdf_path, notes_threshold=notes_threshold)
    print(f"  Extracted {len(pages)} pages")

    # Filter out empty pages
    non_empty = [p for p in pages if p["slide_text"] or p["notes_text"]]
    empty_count = len(pages) - len(non_empty)
    if empty_count:
        print(f"  Skipping {empty_count} empty page(s)")

    # Process in batches
    all_cards = []
    for i in range(0, len(non_empty), batch_size):
        batch = non_empty[i : i + batch_size]
        page_range = f"{batch[0]['page']}-{batch[-1]['page']}" if len(batch) > 1 else str(batch[0]["page"])
        print(f"  Pages {page_range}: generating cards...", end=" ", flush=True)
        try:
            raw = generate_cards_for_batch(batch, model=model, host=host)
            cards = parse_llm_output(raw)
            all_cards.extend(cards)
            print(f"{len(cards)} cards")
        except Exception as e:
            print(f"ERROR: {e}")
            continue

    print(f"\n  Total: {len(all_cards)} cards from {pdf_name}")
    os.makedirs(output_dir, exist_ok=True)
    write_anki_tsv(all_cards, output_dir, pdf_name)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate Anki flashcards from PDF slide decks using a local Ollama LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python pdf_to_anki.py lecture.pdf
  python pdf_to_anki.py ./slides/ --batch
  python pdf_to_anki.py exam_prep.pdf --model llama3.1 -o ./output/
        """,
    )
    parser.add_argument(
        "input",
        help="Path to a PDF file, or a folder (with --batch).",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Treat <input> as a folder and process all PDFs inside it.",
    )
    parser.add_argument(
        "--model",
        default="llama3.1",
        help="Ollama model name (default: llama3.1).",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output directory for TSV files (default: same directory as input).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama host URL (default: http://localhost:11434).",
    )
    parser.add_argument(
        "--notes-threshold",
        type=float,
        default=0.75,
        help="Fraction of page height; text below this is treated as notes (default: 0.75).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Number of pages to send per LLM call (default: 5). Higher = faster but may reduce quality.",
    )

    args = parser.parse_args()

    input_path = os.path.abspath(args.input)

    if args.batch:
        if not os.path.isdir(input_path):
            print(f"Error: {input_path} is not a directory.", file=sys.stderr)
            sys.exit(1)

        pdf_files = sorted(Path(input_path).glob("*.pdf"))
        if not pdf_files:
            print(f"No PDF files found in {input_path}.", file=sys.stderr)
            sys.exit(1)

        output_dir = args.output or input_path
        print(f"Batch mode: {len(pdf_files)} PDF(s) found in {input_path}")

        for pdf_file in pdf_files:
            process_pdf(
                str(pdf_file),
                output_dir,
                model=args.model,
                host=args.host,
                notes_threshold=args.notes_threshold,
                batch_size=args.batch_size,
            )
    else:
        if not os.path.isfile(input_path):
            print(f"Error: {input_path} is not a file.", file=sys.stderr)
            sys.exit(1)

        output_dir = args.output or os.path.dirname(input_path)
        process_pdf(
            input_path,
            output_dir,
            model=args.model,
            host=args.host,
            notes_threshold=args.notes_threshold,
            batch_size=args.batch_size,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()

# Desenvolvido por L. A. Leandro Sao Jose dos Campos - SP - 27/05/2026

import re
import hashlib
from pathlib import Path
from typing import Any

import pdfplumber


PII_PATTERNS: dict[str, re.Pattern] = {
    "cpf": re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"),
    "cnpj": re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"),
    "email": re.compile(r"\b[\w.\-]+@[\w.\-]+\.\w{2,4}\b"),
    "phone": re.compile(r"\b(?:\+?55\s?)?(?:\(?\d{2}\)?\s?)?\d{4,5}-?\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "rg": re.compile(r"\b\d{1,2}\.\d{3}\.\d{3}[\-\s]?\d{0,1}\b"),
    "password": re.compile(r"(?i)(?:password|senha|pwd)\s*[:=]\s*\S+"),
    "api_key": re.compile(r"(?i)(?:api[_-]?key|apikey|token)\s*[:=]\s*\S+"),
}


HEADER_PATTERNS = [
    re.compile(r"^(Cap[ií]tulo\s+\d+[\.\:\s].*)$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^(Se[cç][aã]o\s+\d+[\.\:\s].*)$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^(\d+\.\d+\s+.*)$", re.MULTILINE),
    re.compile(r"^(Item\s+\d+[\.\:\s].*)$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^(ANEXO\s+\w+.*)$", re.IGNORECASE | re.MULTILINE),
]

SECTION_TITLE_PATTERN = re.compile(
    r"^(?:Cap[ií]tulo|Se[cç][aã]o|Item|Anexo)\s", re.IGNORECASE
)


def sanitize_pii(text: str, mask_token: str = "[REDACTED]") -> str:
    for name, pattern in PII_PATTERNS.items():
        text = pattern.sub(mask_token, text)
    return text


def compute_chunk_id(source_file: str, page_number: int, index: int) -> str:
    raw = f"{source_file}_p{page_number}_{index}"
    return f"chunk_{hashlib.md5(raw.encode()).hexdigest()[:12]}"


def extract_pdf_metadata(pdf_path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            doc_info = pdf.metadata
            if doc_info:
                metadata.update({
                    k: v for k, v in doc_info.items() if v
                })
    except Exception:
        pass
    metadata["source_file"] = pdf_path.name
    metadata["file_size_bytes"] = pdf_path.stat().st_size
    return metadata


def detect_section_headers(page_text: str) -> list[tuple[int, str]]:
    headers: list[tuple[int, str]] = []
    seen: set[int] = set()
    for pattern in HEADER_PATTERNS:
        for match in pattern.finditer(page_text):
            line_start = page_text[:match.start()].count("\n") + 1
            if line_start not in seen:
                seen.add(line_start)
                headers.append((line_start, match.group(1).strip()))
    headers.sort(key=lambda x: x[0])
    return headers


def hierarchical_chunk(
    text: str,
    source_file: str,
    page_number: int,
    parent_section: str | None = None,
    chunk_size: int = 1024,
    overlap: int = 128,
) -> list[dict[str, Any]]:
    text = sanitize_pii(text)
    headers = detect_section_headers(text)
    lines = text.split("\n")
    chunks: list[dict[str, Any]] = []
    current_parent = parent_section
    current_sub = None

    if not headers:
        raw_text = "\n".join(lines)
        for i, seg in enumerate(_split_text(raw_text, chunk_size, overlap)):
            chunks.append({
                "id": compute_chunk_id(source_file, page_number, i),
                "text": seg,
                "metadata": {
                    "source_file": source_file,
                    "parent_section": current_parent or "Documento Inteiro",
                    "sub_section": current_sub or "Geral",
                    "page_number": page_number,
                },
            })
        return chunks

    for idx, (line_num, header_text) in enumerate(headers):
        start_line = line_num - 1
        end_line = headers[idx + 1][0] - 1 if idx + 1 < len(headers) else len(lines)
        section_body = "\n".join(lines[start_line:end_line]).strip()
        if not section_body:
            continue

        if SECTION_TITLE_PATTERN.match(header_text):
            current_parent = header_text
            current_sub = None
        else:
            current_sub = header_text

        for i, seg in enumerate(_split_text(section_body, chunk_size, overlap)):
            chunks.append({
                "id": compute_chunk_id(source_file, page_number, i),
                "text": seg,
                "metadata": {
                    "source_file": source_file,
                    "parent_section": current_parent or "Documento Inteiro",
                    "sub_section": current_sub or header_text,
                    "page_number": page_number,
                },
            })

    if not chunks:
        for i, seg in enumerate(_split_text(text, chunk_size, overlap)):
            chunks.append({
                "id": compute_chunk_id(source_file, page_number, i),
                "text": seg,
                "metadata": {
                    "source_file": source_file,
                    "parent_section": parent_section or "Documento Inteiro",
                    "sub_section": "Geral",
                    "page_number": page_number,
                },
            })

    return chunks


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    segments: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            break_point = text.rfind("\n", start, end)
            if break_point > start:
                end = break_point
            else:
                break_point = text.rfind(". ", start, end)
                if break_point > start:
                    end = break_point + 1
        segment = text[start:end].strip()
        if segment:
            segments.append(segment)
        start = end - overlap if end - overlap > start else end
        if start >= len(text):
            break
    return segments


def extract_page_text(page: Any) -> str:
    text = page.extract_text() or ""
    tables = page.extract_tables()
    if tables:
        table_texts: list[str] = []
        for table in tables:
            rows: list[str] = []
            for row in table:
                cleaned = [str(cell).strip() if cell else "" for cell in row]
                rows.append(" | ".join(cleaned))
            table_texts.append("\n".join(rows))
        text += "\n--- TABELA ---\n" + "\n\n".join(table_texts)
    return text


def parse_pdf(
    pdf_path: Path,
    chunk_size: int = 1024,
    overlap: int = 128,
) -> list[dict[str, Any]]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")

    all_chunks: list[dict[str, Any]] = []
    doc_metadata = extract_pdf_metadata(pdf_path)
    parent_section = doc_metadata.get("source_file", pdf_path.stem)

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_text = extract_page_text(page)
            if not page_text.strip():
                continue

            page_chunks = hierarchical_chunk(
                text=page_text,
                source_file=pdf_path.name,
                page_number=page_num,
                parent_section=parent_section,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            all_chunks.extend(page_chunks)

    return all_chunks

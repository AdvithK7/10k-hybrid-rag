"""PDF -> overlapping chunks that never cross a page, so citations have exact pages."""
import re
from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader

ITEM = re.compile(r"^\s*item\s+(\d{1,2}[A-C]?)\s*[.:\u2014-]", re.I)

@dataclass
class Chunk:
    id: str
    company: str
    year: int
    page: int      # 1-based PDF page
    section: str
    text: str

def split_page(text, size=1400, overlap=250):
    """Pack whole lines up to `size` characters, repeating the tail as overlap.
    Line-based, so table rows are not cut in half."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    pieces, cur, length = [], [], 0
    for line in lines:
        if cur and length + len(line) > size:
            pieces.append("\n".join(cur))
            tail, n = [], 0
            for prev in reversed(cur):
                if n + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                n += len(prev) + 1
            cur, length = tail, n
        cur.append(line)
        length += len(line) + 1
    if cur:
        pieces.append("\n".join(cur))
    return pieces

AMOUNT = re.compile(r"\d{1,3},\d{3}\)?$")   # line ending in a figure like 23,646

def table_header(text):
    """Lines above the first row of figures: title, units and column dates."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for i, line in enumerate(lines[:15]):
        if AMOUNT.search(line):
            return "\n".join(lines[:i])
    return ""

def chunk_pdf(path):
    company, year = Path(path).stem.split("_")[:2]
    chunks, section = [], "Front matter"
    for page_no, page in enumerate(PdfReader(path).pages, 1):
        text = page.extract_text() or ""
        header = table_header(text)
        for i, piece in enumerate(split_page(text)):
            heads = [m.group(1).upper() for l in piece.splitlines() if (m := ITEM.match(l))]
            if len(heads) > 3:          # table of contents, not a real heading
                heads = []
            if heads:
                section = f"Item {heads[-1]}"
            if i and header:            # later chunks would otherwise lose it
                piece = header + "\n" + piece
            chunks.append(Chunk(f"{company}-{year}-p{page_no}-{i}", company, int(year),
                                page_no, section, piece))
    return chunks
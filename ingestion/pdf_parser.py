import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf
from pydantic import BaseModel


class PaperChunk(BaseModel):
    chunk_id: str
    content: str
    file_path: str
    section_title: str
    chunk_type: str  # "prose" or "table"
    page_start: int
    page_end: int


class SectionAwarePDFParser:
    # Matches academic headings like "1 Introduction", "3.1 Vision Transformer (ViT)", "A.1 Setup", "ABSTRACT"
    SECTION_REGEX = re.compile(
        r"^("
        r"(\d+(\.\d+)*|[A-Z](\.\d+)*)\.?\s+[A-Z][\w\s\-\(\):,]{1,80}"
        r"|abstract|introduction|related work|background|method|methodology"
        r"|experiments?|results?|discussion|limitations?|conclusions?|acknowledg(e)?ments?"
        r"|references|bibliography|appendix(\s+[A-Z0-9\.:].*)?"
        r")$",
        re.IGNORECASE,
    )

    def __init__(
        self,
        max_chars: int = 1200,
        overlap_chars: int = 200,
        margin_ratio: float = 0.07,
        skip_references: bool = True,
    ):
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.margin_ratio = margin_ratio
        self.skip_references = skip_references

    @staticmethod
    def _make_id(file_name: str, section: str, idx: int, text: str) -> str:
        digest = hashlib.sha256(f"{file_name}:{section}:{idx}:{text}".encode("utf-8")).hexdigest()
        return digest[:32]

    @staticmethod
    def _clean_text(text: str) -> str:
        # Repair line-break hyphenation (e.g., "trans-\nformer" -> "transformer")
        text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
        # Normalize internal whitespace while preserving paragraph breaks
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _estimate_body_font_size(self, doc: pymupdf.Document) -> float:
        """Finds the character-weighted mode font size across the PDF."""
        size_counts: Counter = Counter()
        for page in doc:
            blocks = page.get_text("dict")["blocks"]
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if txt:
                            rounded = round(span["size"], 1)
                            size_counts[rounded] += len(txt)
        return size_counts.most_common(1)[0][0] if size_counts else 10.0

    def _is_heading(self, line_text: str, max_size: float, is_bold: bool, body_size: float) -> bool:
        clean = line_text.strip()
        if len(clean) < 3 or len(clean) > 100:
            return False
        # Skip figure/table captions and lines ending with sentence punctuation
        if re.match(r"^(Figure|Fig\.|Table|Algorithm)\s+\d+", clean, re.IGNORECASE):
            return False
        if clean.endswith(".") and not re.match(r"^\d+\.$", clean):
            return False

        # Rule 1: Noticeably larger font than body text
        if max_size >= body_size + 0.6 and not clean.isdigit():
            return True

        # Rule 2: Bold or ALL-CAPS line matching standard academic section naming
        if (is_bold or clean.isupper()) and self.SECTION_REGEX.match(clean):
            return True

        return False

    def _split_with_overlap(self, text: str) -> List[str]:
        """Splits a long section into overlapping chunks aligned to sentence boundaries."""
        if len(text) <= self.max_chars:
            return [text]

        sentences = re.split(r"(?<=[.!?])\s+|\n\n+", text)
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            # If a single sentence/equation block exceeds max_chars, hard-slice it cleanly
            if len(sent) > self.max_chars:
                if current:
                    chunks.append(" ".join(current))
                    current, current_len = [], 0
                step = self.max_chars - self.overlap_chars
                for i in range(0, len(sent), step):
                    chunks.append(sent[i : i + self.max_chars])
                continue

            if current_len + len(sent) + 1 > self.max_chars and current:
                chunks.append(" ".join(current))
                # Build overlap tail from the end of the previous chunk
                overlap_buf: List[str] = []
                overlap_len = 0
                for prev_sent in reversed(current):
                    if overlap_len + len(prev_sent) + 1 > self.overlap_chars:
                        break
                    overlap_buf.insert(0, prev_sent)
                    overlap_len += len(prev_sent) + 1
                current = overlap_buf + [sent]
                current_len = sum(len(s) + 1 for s in current)
            else:
                current.append(sent)
                current_len += len(sent) + 1

        if current:
            chunks.append(" ".join(current))

        return chunks

    def parse_pdf(self, pdf_path: str) -> List[PaperChunk]:
        path = Path(pdf_path)
        file_name = path.name
        doc = pymupdf.open(str(path))
        body_size = self._estimate_body_font_size(doc)

        # Accumulate sections as dicts: {"title": str, "pages": set[int], "lines": list[str]}
        sections: List[Dict] = [{"title": "Title & Front Matter", "pages": {1}, "lines": []}]
        table_chunks: List[PaperChunk] = []
        in_references = False

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            page_height = page.rect.height
            top_cut = page_height * self.margin_ratio
            bottom_cut = page_height * (1.0 - self.margin_ratio)

            # 1. Detect and extract tables as intact Markdown chunks
            table_rects: List[pymupdf.Rect] = []
            try:
                found_tables = page.find_tables()
                for t_idx, tab in enumerate(found_tables.tables):
                    md_table = tab.to_markdown().strip()
                    # Ignore false-positive 1-row visual boxes
                    if md_table and md_table.count("\n") >= 2:
                        table_rects.append(pymupdf.Rect(tab.bbox))
                        if not in_references:
                            cur_section = sections[-1]["title"]
                            table_chunks.append(
                                PaperChunk(
                                    chunk_id=self._make_id(
                                        file_name, f"{cur_section}_table", page_num * 100 + t_idx, md_table
                                    ),
                                    content=md_table,
                                    file_path=file_name,
                                    section_title=cur_section,
                                    chunk_type="table",
                                    page_start=page_num,
                                    page_end=page_num,
                                )
                            )
            except Exception:
                pass

            # 2. Extract structured prose blocks in reading order
            blocks = page.get_text("dict", sort=True)["blocks"]
            for block in blocks:
                if block.get("type") != 0:
                    continue

                b_rect = pymupdf.Rect(block["bbox"])
                # Crop running headers and page footers
                if b_rect.y1 < top_cut or b_rect.y0 > bottom_cut:
                    continue
                # Skip text already captured cleanly inside a Markdown table
                if any(b_rect.intersects(t_rect) for t_rect in table_rects):
                    continue

                for line in block.get("lines", []):
                    # Skip vertically rotated text (arXiv margin stamps, plot y-axis labels)
                    dx, dy = line.get("dir", (1.0, 0.0))
                    if abs(dx) < 0.9 or abs(dy) > 0.1:
                        continue

                    spans = line.get("spans", [])
                    line_text = "".join(s.get("text", "") for s in spans).strip()
                    if not line_text:
                        continue

                    max_size = max((s["size"] for s in spans), default=body_size)
                    is_bold = any(bool(s["flags"] & 16) for s in spans)

                    if self._is_heading(line_text, max_size, is_bold, body_size):
                        lower = line_text.lower().strip()
                        if self.skip_references and (
                            lower.startswith("references") or lower.startswith("bibliography")
                        ):
                            in_references = True
                            continue
                        if lower.startswith("appendix"):
                            in_references = False

                        if not in_references:
                            sections.append(
                                {"title": line_text, "pages": {page_num}, "lines": []}
                            )
                    elif not in_references:
                        sections[-1]["lines"].append(line_text)
                        sections[-1]["pages"].add(page_num)

        doc.close()

        # 3. Clean and chunk each prose section with overlap
        prose_chunks: List[PaperChunk] = []
        for sec in sections:
            raw_text = "\n".join(sec["lines"])
            cleaned = self._clean_text(raw_text)
            if len(cleaned) < 40:
                continue

            p_start, p_end = min(sec["pages"]), max(sec["pages"])
            split_texts = self._split_with_overlap(cleaned)
            for idx, chunk_text in enumerate(split_texts):
                prose_chunks.append(
                    PaperChunk(
                        chunk_id=self._make_id(file_name, sec["title"], idx, chunk_text),
                        content=chunk_text,
                        file_path=file_name,
                        section_title=sec["title"],
                        chunk_type="prose",
                        page_start=p_start,
                        page_end=p_end,
                    )
                )

        return prose_chunks + table_chunks
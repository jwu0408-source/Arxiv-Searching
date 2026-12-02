"""PDF에서 섹션(청크), 표, 이미지 추출 (PyMuPDF)"""
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF (구버전에서는 import fitz)

logger = logging.getLogger(__name__)

CHUNK_CHARS = 3000          # 섹션 청크 최대 길이(문자). 대략 700~800 토큰
MIN_IMAGE_SIDE = 100        # 이보다 작은 이미지(아이콘, 로고 등)는 건너뜀

# 섹션 제목으로 보는 패턴: "1 Introduction", "3.2 Training Details", "Abstract" 등
HEADING_RE = re.compile(r"^(?:[IVX]+\.|\d+(?:\.\d+)*\.?)?\s*[A-Z][A-Za-z0-9 ,:&()\-/]{2,70}$")
KNOWN_TYPES = {
    "abstract": "abstract",
    "introduction": "introduction",
    "related work": "related_work",
    "background": "background",
    "method": "method",
    "methods": "method",
    "methodology": "method",
    "approach": "method",
    "experiment": "experiments",
    "experiments": "experiments",
    "evaluation": "experiments",
    "results": "results",
    "discussion": "discussion",
    "limitations": "limitations",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "appendix": "appendix",
}
STOP_HEADINGS = {"references", "bibliography", "acknowledgments", "acknowledgements"}


@dataclass
class Section:
    section_type: str
    title: str
    content: str
    page_number: int


@dataclass
class Table:
    rows: List[List[str]]
    caption: str
    page_number: int

    def as_text(self) -> str:
        body = "\n".join(" | ".join(c or "" for c in row) for row in self.rows)
        return f"{self.caption}\n{body}".strip()


@dataclass
class ImageItem:
    data: bytes
    fmt: str
    width: int
    height: int
    page_number: int
    image_index: int
    caption: str = ""


@dataclass
class PdfContent:
    sections: List[Section] = field(default_factory=list)
    tables: List[Table] = field(default_factory=list)
    images: List[ImageItem] = field(default_factory=list)


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(\w)", r"\1", text)      # 줄 끝 하이픈 연결
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)  # 블록 내부 줄바꿈 제거
    return re.sub(r"\s{2,}", " ", text).strip()


def _heading_name(text: str) -> Optional[str]:
    """블록이 섹션 제목처럼 보이면 번호를 뗀 제목을 돌려줍니다."""
    if len(text) > 80 or "\n" in text.strip():
        return None
    if not HEADING_RE.match(text):
        return None
    name = re.sub(r"^(?:[IVX]+\.|\d+(?:\.\d+)*\.?)\s*", "", text).strip()
    lower = name.lower()
    # 번호가 붙어 있거나, 알려진 섹션 이름일 때만 제목으로 인정 (오탐 줄이기)
    numbered = name != text.strip()
    if numbered or lower in KNOWN_TYPES or lower in STOP_HEADINGS:
        return name
    return None


def _section_type(title: str) -> str:
    lower = title.lower()
    for key, value in KNOWN_TYPES.items():
        if lower == key or lower.startswith(key + " "):
            return value
    return "body"


def _split_chunks(text: str, limit: int = CHUNK_CHARS) -> List[str]:
    """문장 경계 기준으로 긴 텍스트를 나눕니다."""
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for s in sentences:
        if current and len(current) + len(s) + 1 > limit:
            chunks.append(current)
            current = s
        else:
            current = f"{current} {s}".strip()
    if current:
        chunks.append(current)
    # 문장 하나가 너무 긴 경우 강제로 자르기
    out = []
    for c in chunks:
        out.extend(c[i:i + limit] for i in range(0, len(c), limit))
    return out


def _nearest_caption(blocks, prefixes: Tuple[str, ...], y: float) -> str:
    candidates = [
        (abs(b[1] - y), _clean(b[4]))
        for b in blocks
        if b[6] == 0 and _clean(b[4]).startswith(prefixes)
    ]
    return min(candidates)[1] if candidates else ""


def extract_sections(doc: fitz.Document) -> List[Section]:
    sections: List[Section] = []
    title, page_of_title, buf = "Preamble", 1, []
    stopped = False

    def flush():
        text = " ".join(buf).strip()
        if text:
            stype = _section_type(title)
            for chunk in _split_chunks(text):
                sections.append(Section(stype, title, chunk, page_of_title))

    for page_index, page in enumerate(doc):
        if stopped:
            break
        for b in page.get_text("blocks", sort=True):
            if b[6] != 0:          # 0 = 텍스트 블록
                continue
            raw = b[4].strip()
            if not raw:
                continue
            heading = _heading_name(raw)
            if heading:
                flush()
                if heading.lower() in STOP_HEADINGS:
                    stopped = True   # 참고문헌 이후는 저장하지 않음
                    break
                title, page_of_title, buf = heading, page_index + 1, []
            else:
                buf.append(_clean(raw))
    if not stopped:
        flush()
    return sections


def extract_tables(doc: fitz.Document) -> List[Table]:
    tables: List[Table] = []
    for page_index, page in enumerate(doc):
        try:
            found = page.find_tables()
        except Exception as e:  # 일부 PDF에서 실패할 수 있음
            logger.debug(f"표 탐지 실패 (p.{page_index + 1}): {e}")
            continue
        if not found.tables:
            continue
        blocks = page.get_text("blocks")
        for t in found.tables:
            rows = [[_clean(c) if c else "" for c in row] for row in t.extract()]
            if len(rows) < 2:
                continue
            # 모든 행이 비어 있는 열 제거
            keep = [j for j in range(max(len(r) for r in rows))
                    if any(j < len(r) and r[j] for r in rows)]
            rows = [[r[j] if j < len(r) else "" for j in keep] for r in rows]
            caption = _nearest_caption(blocks, ("Table",), t.bbox[1])
            tables.append(Table(rows, caption, page_index + 1))
    return tables


def extract_images(doc: fitz.Document) -> List[ImageItem]:
    images: List[ImageItem] = []
    seen = set()
    for page_index, page in enumerate(doc):
        blocks = page.get_text("blocks")
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                info = doc.extract_image(xref)
            except Exception as e:
                logger.debug(f"이미지 추출 실패: {e}")
                continue
            if min(info["width"], info["height"]) < MIN_IMAGE_SIDE:
                continue
            rects = page.get_image_rects(xref)
            y = rects[0].y1 if rects else 0
            caption = _nearest_caption(blocks, ("Figure", "Fig."), y)
            images.append(ImageItem(
                data=info["image"], fmt=info["ext"],
                width=info["width"], height=info["height"],
                page_number=page_index + 1, image_index=img_index,
                caption=caption,
            ))
    return images


def process_pdf(pdf_bytes: bytes, with_images: bool = True) -> PdfContent:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return PdfContent(
            sections=extract_sections(doc),
            tables=extract_tables(doc),
            images=extract_images(doc) if with_images else [],
        )
    finally:
        doc.close()

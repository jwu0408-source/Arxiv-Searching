"""arXiv 논문 수집 → PDF 추출 → OpenAI 임베딩 → PostgreSQL 저장

사용 예:
    python pipeline.py --init-db
    python pipeline.py --query 'cat:cs.CL AND abs:"large language models"' --max 10
    python pipeline.py --query 'cat:cs.CL' --max 50 --no-pdf     # 메타데이터+초록만
"""
import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import List, Optional

import arxiv
import requests
from psycopg2.extras import execute_values

from db import get_connection, init_db
from embeddings import embed_texts
from pdf_extract import PdfContent, process_pdf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("pipeline")
logging.getLogger("arxiv").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

USER_AGENT = "arxiv-vector-pipeline/1.0"


@dataclass
class PaperMetadata:
    paper_id: str
    version: str
    title: str
    abstract: str
    authors: List[str]
    categories: List[str]
    category_primary: str
    published_date: date
    updated_date: date
    paper_url: str
    pdf_url: str


def split_version(short_id: str):
    m = re.match(r"^(.*?)(v\d+)?$", short_id)
    return m.group(1), (m.group(2) or "")


def fetch_papers(query: str, max_results: int) -> List[PaperMetadata]:
    """arXiv API 조회 (arxiv 라이브러리가 3초 간격과 재시도를 처리합니다)."""
    client = arxiv.Client(page_size=min(max_results, 100), delay_seconds=3, num_retries=5)
    search = arxiv.Search(query=query, max_results=max_results,
                          sort_by=arxiv.SortCriterion.SubmittedDate)
    papers = []
    for r in client.results(search):          # 동기 제너레이터 (async for 아님)
        pid, ver = split_version(r.get_short_id())
        papers.append(PaperMetadata(
            paper_id=pid, version=ver,
            title=" ".join(r.title.split()),
            abstract=" ".join(r.summary.split()),
            authors=[a.name for a in r.authors],
            categories=list(r.categories),
            category_primary=r.primary_category,
            published_date=r.published.date(),
            updated_date=r.updated.date(),
            paper_url=r.entry_id,
            pdf_url=r.pdf_url,
        ))
    logger.info(f"arXiv에서 {len(papers)}편 조회")
    return papers


def download_pdf(paper: PaperMetadata) -> Optional[bytes]:
    try:
        resp = requests.get(paper.pdf_url, headers={"User-Agent": USER_AGENT}, timeout=60)
        if resp.status_code == 200 and resp.content[:4] == b"%PDF":
            return resp.content
        logger.warning(f"[{paper.paper_id}] PDF 다운로드 실패: HTTP {resp.status_code}")
    except requests.RequestException as e:
        logger.warning(f"[{paper.paper_id}] PDF 다운로드 오류: {e}")
    return None


def already_processed(conn, paper: PaperMetadata, need_pdf: bool) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT version, pdf_processed FROM papers WHERE paper_id = %s",
                    (paper.paper_id,))
        row = cur.fetchone()
    if not row:
        return False
    version, pdf_done = row
    return version == paper.version and (pdf_done or not need_pdf)


def store_paper(conn, paper: PaperMetadata, content: Optional[PdfContent]) -> None:
    # ---- 임베딩을 한 번에 생성 (API 호출 수 최소화) ----
    texts = [f"{paper.title}\n\n{paper.abstract}"]
    sections = content.sections if content else []
    tables = content.tables if content else []
    texts += [f"{s.title}\n{s.content}" for s in sections]
    texts += [t.as_text() for t in tables]
    vectors = embed_texts(texts)
    paper_vec = vectors[0]
    section_vecs = vectors[1:1 + len(sections)]
    table_vecs = vectors[1 + len(sections):]

    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO papers (paper_id, version, title, abstract, published_date, updated_date,
                                paper_url, pdf_url, category_primary, categories,
                                pdf_processed, embedding)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (paper_id) DO UPDATE SET
                version = EXCLUDED.version,
                title = EXCLUDED.title,
                abstract = EXCLUDED.abstract,
                updated_date = EXCLUDED.updated_date,
                pdf_url = EXCLUDED.pdf_url,
                categories = EXCLUDED.categories,
                category_primary = EXCLUDED.category_primary,
                pdf_processed = EXCLUDED.pdf_processed OR papers.pdf_processed,
                embedding = EXCLUDED.embedding
        """, (paper.paper_id, paper.version, paper.title, paper.abstract,
              paper.published_date, paper.updated_date, paper.paper_url, paper.pdf_url,
              paper.category_primary, paper.categories, content is not None, paper_vec))

        # ---- 저자 ----
        cur.execute("DELETE FROM paper_authors WHERE paper_id = %s", (paper.paper_id,))
        for pos, name in enumerate(paper.authors):
            cur.execute("""
                INSERT INTO authors (name) VALUES (%s)
                ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
                RETURNING author_id
            """, (name,))
            author_id = cur.fetchone()[0]
            cur.execute("""
                INSERT INTO paper_authors (paper_id, author_id, author_position)
                VALUES (%s,%s,%s) ON CONFLICT DO NOTHING
            """, (paper.paper_id, author_id, pos))

        if content is None:
            return

        # ---- 본문: 다시 처리할 때를 위해 기존 데이터 삭제 후 저장 ----
        for table in ("paper_sections", "paper_tables", "paper_images"):
            cur.execute(f"DELETE FROM {table} WHERE paper_id = %s", (paper.paper_id,))

        if sections:
            execute_values(cur, """
                INSERT INTO paper_sections
                    (paper_id, section_type, section_number, title, content, page_number, embedding)
                VALUES %s
            """, [(paper.paper_id, s.section_type, i, s.title, s.content, s.page_number, v)
                  for i, (s, v) in enumerate(zip(sections, section_vecs))])

        if tables:
            execute_values(cur, """
                INSERT INTO paper_tables
                    (paper_id, table_number, caption, content, page_number, embedding)
                VALUES %s
            """, [(paper.paper_id, i, t.caption, json.dumps(t.rows, ensure_ascii=False),
                   t.page_number, v)
                  for i, (t, v) in enumerate(zip(tables, table_vecs))])

        for img in content.images:
            cur.execute("""
                INSERT INTO paper_images
                    (paper_id, page_number, image_index, caption, format, width, height, image_data)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT DO NOTHING
            """, (paper.paper_id, img.page_number, img.image_index, img.caption,
                  img.fmt, img.width, img.height, img.data))


def run_pipeline(query: str, max_results: int, with_pdf: bool = True,
                 with_images: bool = True, force: bool = False) -> None:
    conn = get_connection()
    ok = skipped = failed = 0
    try:
        for paper in fetch_papers(query, max_results):
            if not force and already_processed(conn, paper, with_pdf):
                skipped += 1
                continue
            try:
                content = None
                if with_pdf:
                    pdf = download_pdf(paper)
                    if pdf:
                        content = process_pdf(pdf, with_images=with_images)
                    time.sleep(1)  # arXiv 서버 부담 줄이기
                store_paper(conn, paper, content)
                conn.commit()
                ok += 1
                detail = (f"섹션 {len(content.sections)} / 표 {len(content.tables)} / "
                          f"이미지 {len(content.images)}") if content else "초록만"
                logger.info(f"[{paper.paper_id}] 저장 완료 ({detail}) - {paper.title[:60]}")
            except Exception as e:
                conn.rollback()
                failed += 1
                logger.error(f"[{paper.paper_id}] 저장 실패: {e}")
    finally:
        conn.close()
    logger.info(f"완료: 저장 {ok}, 건너뜀 {skipped}, 실패 {failed}")


def main():
    p = argparse.ArgumentParser(description="arXiv → pgvector 수집 파이프라인")
    p.add_argument("--init-db", action="store_true", help="schema.sql 실행 (테이블 생성)")
    p.add_argument("--query", default=None,
                   help='arXiv 검색식 (기본: cat:cs.CL AND (abs:"large language models" OR abs:LLM))')
    p.add_argument("--max", type=int, default=10, help="가져올 논문 수")
    p.add_argument("--no-pdf", action="store_true", help="PDF를 받지 않고 초록만 저장")
    p.add_argument("--no-images", action="store_true", help="이미지는 저장하지 않음")
    p.add_argument("--force", action="store_true", help="이미 저장된 논문도 다시 처리")
    args = p.parse_args()

    if args.init_db:
        init_db()
        if args.query is None:      # --init-db 만 주면 테이블만 만들고 종료
            return
    query = args.query or 'cat:cs.CL AND (abs:"large language models" OR abs:LLM)'
    run_pipeline(query, args.max, with_pdf=not args.no_pdf,
                 with_images=not args.no_images, force=args.force)


if __name__ == "__main__":
    main()

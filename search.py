"""벡터 검색 함수 모음

distance = 코사인 거리 (0에 가까울수록 비슷함)
similarity = 1 - distance (1에 가까울수록 비슷함)

터미널에서 바로 써보기:
    python search.py "retrieval augmented generation for long documents"
"""
import sys
from typing import Any, Dict, List, Optional

from psycopg2.extras import RealDictCursor

from db import get_connection
from embeddings import embed_text


def _set_ef_search(cur, value: int = 100):
    # HNSW 검색 품질 (높을수록 정확, 느림). 필터와 함께 쓸 때 결과가 줄어드는 것을 막아줌
    cur.execute(f"SET LOCAL hnsw.ef_search = {int(value)}")


def search_papers(conn, query: str, categories: Optional[List[str]] = None,
                  date_from: Optional[str] = None, date_to: Optional[str] = None,
                  limit: int = 10) -> List[Dict[str, Any]]:
    """초록(논문 단위) 임베딩으로 논문 검색"""
    qvec = embed_text(query)
    sql = """
        SELECT p.paper_id, p.title, p.abstract, p.published_date, p.categories,
               (SELECT string_agg(a.name, ', ' ORDER BY pa.author_position)
                  FROM paper_authors pa JOIN authors a USING (author_id)
                 WHERE pa.paper_id = p.paper_id) AS authors,
               1 - (p.embedding <=> %(q)s) AS similarity
        FROM papers p
        WHERE p.embedding IS NOT NULL
    """
    params: Dict[str, Any] = {"q": qvec, "limit": limit}
    if categories:
        sql += " AND p.categories && %(cats)s"
        params["cats"] = categories
    if date_from:
        sql += " AND p.published_date >= %(dfrom)s"
        params["dfrom"] = date_from
    if date_to:
        sql += " AND p.published_date <= %(dto)s"
        params["dto"] = date_to
    sql += " ORDER BY p.embedding <=> %(q)s LIMIT %(limit)s"

    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        _set_ef_search(cur)
        cur.execute(sql, params)
        return cur.fetchall()


def search_sections(conn, query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """본문 청크 검색. 논문별로 가장 비슷한 청크 하나만 돌려줍니다."""
    qvec = embed_text(query)
    sql = """
        WITH hits AS (
            SELECT s.paper_id, s.title AS section_title, s.section_type, s.content,
                   s.page_number, s.embedding <=> %(q)s AS distance
            FROM paper_sections s
            ORDER BY s.embedding <=> %(q)s
            LIMIT %(pool)s
        ), best AS (
            SELECT DISTINCT ON (paper_id) *
            FROM hits ORDER BY paper_id, distance
        )
        SELECT b.paper_id, p.title, b.section_title, b.section_type, b.content,
               b.page_number, 1 - b.distance AS similarity
        FROM best b JOIN papers p USING (paper_id)
        ORDER BY b.distance
        LIMIT %(limit)s
    """
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        _set_ef_search(cur, 200)
        cur.execute(sql, {"q": qvec, "pool": limit * 10, "limit": limit})
        return cur.fetchall()


def search_tables(conn, query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """표 내용 검색"""
    qvec = embed_text(query)
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        _set_ef_search(cur)
        cur.execute("""
            SELECT t.paper_id, p.title, t.caption, t.page_number, t.content,
                   1 - (t.embedding <=> %(q)s) AS similarity
            FROM paper_tables t JOIN papers p USING (paper_id)
            ORDER BY t.embedding <=> %(q)s
            LIMIT %(limit)s
        """, {"q": qvec, "limit": limit})
        return cur.fetchall()


def find_similar_papers(conn, paper_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """특정 논문과 비슷한 논문 (OpenAI 호출 없음, DB 안의 임베딩 사용)"""
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        _set_ef_search(cur)
        cur.execute("""
            SELECT p.paper_id, p.title, p.abstract, p.published_date,
                   1 - (p.embedding <=> src.embedding) AS similarity
            FROM papers p,
                 (SELECT embedding FROM papers WHERE paper_id = %(id)s) src
            WHERE p.paper_id <> %(id)s AND p.embedding IS NOT NULL
            ORDER BY p.embedding <=> src.embedding
            LIMIT %(limit)s
        """, {"id": paper_id, "limit": limit})
        return cur.fetchall()


def search_by_author(conn, name: str, limit: int = 20) -> List[Dict[str, Any]]:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            SELECT p.paper_id, p.title, p.published_date,
                   string_agg(a2.name, ', ' ORDER BY pa2.author_position) AS authors
            FROM authors a
            JOIN paper_authors pa ON pa.author_id = a.author_id
            JOIN papers p ON p.paper_id = pa.paper_id
            JOIN paper_authors pa2 ON pa2.paper_id = p.paper_id
            JOIN authors a2 ON a2.author_id = pa2.author_id
            WHERE a.name ILIKE %(pat)s
            GROUP BY p.paper_id, p.title, p.published_date
            ORDER BY p.published_date DESC
            LIMIT %(limit)s
        """, {"pat": f"%{name}%", "limit": limit})
        return cur.fetchall()


def ranked_search(conn, query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """유사도 80% + 최신성 20% 가중 점수 (원본 calculate_paper_relevance 대체)"""
    candidates = search_papers(conn, query, limit=limit * 5)
    from datetime import date
    today = date.today()
    for r in candidates:
        years = (today - r["published_date"]).days / 365.0
        recency = max(0.0, 1.0 - years / 10.0)
        r["score"] = 0.8 * float(r["similarity"]) + 0.2 * recency
    candidates.sort(key=lambda r: r["score"], reverse=True)
    return candidates[:limit]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "retrieval augmented generation"
    conn = get_connection()
    try:
        print(f'\n== 논문 검색: "{q}" ==')
        for r in search_papers(conn, q, limit=5):
            print(f"{r['similarity']:.3f}  {r['paper_id']}  {r['title']}")
        print("\n== 본문 검색 ==")
        for r in search_sections(conn, q, limit=5):
            print(f"{r['similarity']:.3f}  {r['paper_id']}  [{r['section_title']}] "
                  f"{r['content'][:100]}...")
    finally:
        conn.close()

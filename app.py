"""연구 검색 대시보드 (FastAPI + htmx)

실행:  uvicorn app:app --reload
브라우저: http://localhost:8000
"""
from html import escape

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

import search
from db import get_connection

app = FastAPI(title="arXiv Vector Search")
templates = Jinja2Templates(directory="templates")


def _table(headers, rows) -> str:
    if not rows:
        return "<p class='empty'>결과가 없습니다.</p>"
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table class='result-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _paper_link(pid: str, title: str) -> str:
    return (f"<a href='https://arxiv.org/abs/{escape(pid)}' target='_blank'>{escape(title)}</a>"
            f"<br><button class='link' hx-get='/similar/{escape(pid)}' hx-target='#results'>"
            f"비슷한 논문</button>")


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*), count(*) FILTER (WHERE pdf_processed) FROM papers")
            total, with_pdf = cur.fetchone()
            cur.execute("SELECT count(*) FROM paper_sections")
            sections = cur.fetchone()[0]
    finally:
        conn.close()
    return templates.TemplateResponse(request, "index.html", {
        "total": total, "with_pdf": with_pdf, "sections": sections,
    })


@app.get("/search/semantic", response_class=HTMLResponse)
def semantic_search(q: str = "", category: str = "", date_from: str = ""):
    if len(q.strip()) < 3:
        return ""
    conn = get_connection()
    try:
        rows = search.search_papers(conn, q, categories=[category] if category else None,
                                    date_from=date_from or None, limit=15)
    finally:
        conn.close()
    return _table(["유사도", "논문", "저자", "날짜", "초록"], [
        (f"{r['similarity']:.3f}", _paper_link(r["paper_id"], r["title"]),
         escape(r["authors"] or ""), r["published_date"],
         escape((r["abstract"] or "")[:250]) + "…")
        for r in rows])


@app.get("/search/sections", response_class=HTMLResponse)
def section_search(q: str = ""):
    if len(q.strip()) < 3:
        return ""
    conn = get_connection()
    try:
        rows = search.search_sections(conn, q, limit=15)
    finally:
        conn.close()
    return _table(["유사도", "논문", "섹션", "본문 일부"], [
        (f"{r['similarity']:.3f}", _paper_link(r["paper_id"], r["title"]),
         f"{escape(r['section_title'] or '')}<br><small>p.{r['page_number']}</small>",
         escape(r["content"][:350]) + "…")
        for r in rows])


@app.get("/search/tables", response_class=HTMLResponse)
def table_search(q: str = ""):
    if len(q.strip()) < 3:
        return ""
    conn = get_connection()
    try:
        rows = search.search_tables(conn, q, limit=10)
    finally:
        conn.close()
    out = []
    for r in rows:
        data = r["content"] or []
        preview = "<br>".join(escape(" | ".join(map(str, row))) for row in data[:4])
        out.append((f"{r['similarity']:.3f}", _paper_link(r["paper_id"], r["title"]),
                    escape(r["caption"] or "(캡션 없음)"), f"<small>{preview}</small>"))
    return _table(["유사도", "논문", "캡션", "표 미리보기"], out)


@app.get("/search/author", response_class=HTMLResponse)
def author_search(q: str = ""):
    if len(q.strip()) < 2:
        return ""
    conn = get_connection()
    try:
        rows = search.search_by_author(conn, q)
    finally:
        conn.close()
    return _table(["논문", "저자", "날짜"], [
        (_paper_link(r["paper_id"], r["title"]), escape(r["authors"]), r["published_date"])
        for r in rows])


@app.get("/similar/{paper_id:path}", response_class=HTMLResponse)
def similar(paper_id: str):
    conn = get_connection()
    try:
        rows = search.find_similar_papers(conn, paper_id)
    finally:
        conn.close()
    title = f"<h3>{escape(paper_id)} 와 비슷한 논문</h3>"
    return title + _table(["유사도", "논문", "날짜"], [
        (f"{r['similarity']:.3f}", _paper_link(r["paper_id"], r["title"]), r["published_date"])
        for r in rows])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

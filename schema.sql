-- ============================================================
-- arXiv 벡터 검색 스키마 (pgvector + OpenAI text-embedding-3-small)
-- 텍스트 임베딩 차원: 1536
-- DBeaver에서 직접 실행하거나, docker compose 최초 기동 시 자동 실행됩니다.
-- 이미 테이블이 있어도 다시 실행할 수 있도록 IF NOT EXISTS 를 사용합니다.
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- 논문 (초록 임베딩 = 논문 단위 임베딩)
CREATE TABLE IF NOT EXISTS papers (
    paper_id         TEXT PRIMARY KEY,          -- 예: 2401.12345 (버전 제외)
    version          TEXT,                      -- 예: v2
    title            TEXT NOT NULL,
    abstract         TEXT,
    published_date   DATE NOT NULL,
    updated_date     DATE,
    paper_url        TEXT,
    pdf_url          TEXT,
    category_primary TEXT,
    categories       TEXT[],
    download_date    TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    pdf_processed    BOOLEAN DEFAULT FALSE,
    embedding        vector(1536)
);

CREATE INDEX IF NOT EXISTS papers_embedding_idx
    ON papers USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS papers_published_idx ON papers (published_date);
CREATE INDEX IF NOT EXISTS papers_categories_idx ON papers USING gin (categories);

-- 저자
CREATE TABLE IF NOT EXISTS authors (
    author_id   SERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    email       TEXT,
    affiliation TEXT
);

-- 논문-저자 연결
CREATE TABLE IF NOT EXISTS paper_authors (
    paper_id         TEXT REFERENCES papers(paper_id) ON DELETE CASCADE,
    author_id        INTEGER REFERENCES authors(author_id) ON DELETE CASCADE,
    author_position  INTEGER NOT NULL,
    is_corresponding BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (paper_id, author_id)
);
CREATE INDEX IF NOT EXISTS paper_authors_author_idx ON paper_authors (author_id);

-- 본문 섹션(청크) — 긴 섹션은 여러 청크로 나뉘어 저장됩니다
CREATE TABLE IF NOT EXISTS paper_sections (
    section_id     SERIAL PRIMARY KEY,
    paper_id       TEXT REFERENCES papers(paper_id) ON DELETE CASCADE,
    section_type   TEXT NOT NULL,      -- introduction, method, experiments, ... / body
    section_number INTEGER NOT NULL,   -- 논문 안에서의 순서
    title          TEXT,               -- 원래 섹션 제목
    content        TEXT,
    page_number    INTEGER,
    embedding      vector(1536),
    UNIQUE (paper_id, section_number)
);

CREATE INDEX IF NOT EXISTS paper_sections_embedding_idx
    ON paper_sections USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 표 (PyMuPDF find_tables 로 추출, 표 내용을 텍스트로 임베딩)
CREATE TABLE IF NOT EXISTS paper_tables (
    table_id     SERIAL PRIMARY KEY,
    paper_id     TEXT REFERENCES papers(paper_id) ON DELETE CASCADE,
    table_number INTEGER NOT NULL,
    caption      TEXT,
    content      JSONB,                -- 2차원 배열 형태의 표 데이터
    page_number  INTEGER,
    embedding    vector(1536),
    UNIQUE (paper_id, table_number)
);

CREATE INDEX IF NOT EXISTS paper_tables_embedding_idx
    ON paper_tables USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 이미지 (원본 바이트와 메타데이터만 저장. OpenAI에는 이미지 임베딩 API가 없어서
-- embedding 은 비워 둡니다. 나중에 CLIP 등을 붙이면 vector(512)에 채우면 됩니다)
CREATE TABLE IF NOT EXISTS paper_images (
    image_id    SERIAL PRIMARY KEY,
    paper_id    TEXT REFERENCES papers(paper_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    image_index INTEGER NOT NULL,
    caption     TEXT,
    format      TEXT,
    width       INTEGER,
    height      INTEGER,
    image_data  BYTEA,
    embedding   vector(512),
    UNIQUE (paper_id, page_number, image_index)
);

-- 인용 (추출 로직은 아직 없음. 구조만 유지)
CREATE TABLE IF NOT EXISTS citations (
    citation_id      SERIAL PRIMARY KEY,
    citing_paper_id  TEXT REFERENCES papers(paper_id) ON DELETE CASCADE,
    cited_paper_id   TEXT,
    citation_context TEXT,
    confidence       FLOAT,
    CHECK (citing_paper_id <> cited_paper_id)
);
CREATE INDEX IF NOT EXISTS citations_citing_idx ON citations (citing_paper_id);
CREATE INDEX IF NOT EXISTS citations_cited_idx  ON citations (cited_paper_id);

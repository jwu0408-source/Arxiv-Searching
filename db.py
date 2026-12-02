"""PostgreSQL(pgvector) 연결 도우미"""
import logging
from pathlib import Path

import psycopg2
from pgvector.psycopg2 import register_vector

from config import DB_CONFIG

logger = logging.getLogger(__name__)
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def get_connection():
    """DB에 연결하고 vector 타입을 numpy 배열과 자동 변환되도록 등록합니다."""
    conn = psycopg2.connect(**DB_CONFIG)
    # register_vector 는 vector 확장이 이미 있어야 동작합니다
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    register_vector(conn)
    return conn


def init_db():
    """schema.sql 을 실행해 확장과 테이블을 만듭니다 (여러 번 실행해도 안전)."""
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.commit()
        logger.info("스키마 생성 완료")
    finally:
        conn.close()


def verify_pgvector(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
        row = cur.fetchone()
    return row is not None

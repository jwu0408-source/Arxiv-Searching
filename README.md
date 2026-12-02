# arXiv 벡터 검색 (pgvector + OpenAI)

원본 `fullapp.py`(O'Reilly 예제)를 Docker PostgreSQL + OpenAI 임베딩 환경에서
바로 실행되도록 고친 버전입니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `docker-compose.yml` | pgvector가 들어 있는 PostgreSQL 16 컨테이너 |
| `schema.sql` | 테이블/인덱스 생성 SQL (DBeaver에서 실행해도 됨) |
| `.env.example` | OpenAI 키, DB 접속 정보 템플릿 |
| `config.py` | `.env` 읽기 |
| `db.py` | DB 연결 (`register_vector`로 numpy ↔ vector 자동 변환) |
| `embeddings.py` | OpenAI 임베딩 (배치, 재시도, 토큰 한도 자르기) |
| `pdf_extract.py` | PDF에서 섹션·표·이미지 추출 (PyMuPDF) |
| `pipeline.py` | arXiv 수집 → PDF 처리 → 임베딩 → 저장 (CLI) |
| `search.py` | 검색 함수 (초록·본문·표·저자·비슷한 논문) |
| `app.py`, `templates/index.html` | 웹 검색 화면 (FastAPI + htmx) |

## 실행 순서

```bash
# 1) DB 띄우기 (처음 만들 때 schema.sql 이 자동 실행됨)
docker compose up -d

# 2) 파이썬 패키지 설치
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3) 설정 파일
cp .env.example .env             # OPENAI_API_KEY 입력

# 4) 테이블 생성 (기존 컨테이너를 쓰는 경우. 여러 번 실행해도 안전)
python pipeline.py --init-db

# 5) 논문 수집 — 처음에는 적게
python pipeline.py --max 5
python pipeline.py --query 'cat:cs.CL AND abs:"retrieval augmented"' --max 20
python pipeline.py --max 100 --no-pdf      # 초록만 빠르게 (PDF 처리 생략)

# 6) 터미널에서 검색 테스트
python search.py "how to reduce hallucination in LLMs"

# 7) 웹 화면
uvicorn app:app --reload          # http://localhost:8000
```

## DBeaver

필수는 아니고 데이터 확인용입니다. `localhost:5432`, DB `research_db`,
사용자/비밀번호 `postgres` / `postgres` 로 접속하세요.

```sql
SELECT paper_id, title, published_date, pdf_processed FROM papers ORDER BY published_date DESC;
SELECT paper_id, section_type, title, left(content, 80) FROM paper_sections LIMIT 20;
```

## 원본 코드에서 바뀐 점

**환경**
- 직접 빌드하던 Dockerfile 대신 `pgvector/pgvector:pg16` 이미지 사용
- DB 비밀번호·API 키를 코드에서 빼서 `.env` 로 이동

**임베딩**
- SentenceTransformer(768/384차원) → OpenAI `text-embedding-3-small`(1536차원)
- 한 논문의 초록·섹션·표를 한 번에 배치 요청 (API 호출 수 절감)
- 8191 토큰 한도 초과 텍스트 자동 자르기, 요청 실패 시 재시도
- 이미지: OpenAI에 이미지 임베딩 API가 없어서 원본만 저장 (`embedding` 컬럼은 비워 둠)

**스키마**
- HNSW 인덱스의 잘못된 옵션(`dim`, `ef_search`) 제거 → `ef_search`는 검색 시 `SET`
- 버전 붙은 arXiv ID 때문에 실패하던 `CHECK` 제거, 버전은 `version` 컬럼에 따로 저장
- `authors.name` 을 UNIQUE 로 (코드의 `ON CONFLICT (name)` 과 일치)
- 코드와 컬럼 이름 통일 (`arxiv_id`/`publication_date`/`abstract_embedding` 등 → 스키마 기준)
- `ON DELETE CASCADE` 추가, 모든 구문 `IF NOT EXISTS` 로 재실행 가능하게

**파이프라인 버그**
- `async for client.results(...)` → 일반 `for` (arxiv 라이브러리는 동기)
- 존재하지 않는 `author.affiliation`, `block["text"]` 사용 제거
- 이미지가 텍스트 블록 수만큼 중복 저장되던 문제 수정
- 섹션 제목 인식 후 긴 섹션은 약 3000자 단위로 나눠 저장, 참고문헌 이후는 제외
- 표 추출을 camelot → PyMuPDF `find_tables()` 로 교체 (추가 설치 불필요)
- 같은 버전의 논문은 다시 처리하지 않고 건너뜀 (`--force`로 강제 재처리)
- 논문 하나가 실패해도 전체가 멈추지 않도록 논문 단위로 커밋/롤백

**검색·웹**
- 벡터 검색이 아니던 `/search/semantic` 을 실제 pgvector 검색으로 교체
- 본문(청크)·표 검색, "비슷한 논문" 버튼 추가
- 결과에 `similarity = 1 - 코사인 거리` 표시 (1에 가까울수록 비슷함)
- HTML 출력 이스케이프 처리

**빠진 것 (원본에서도 실제 동작하지 않던 부분)**
- 수식 추출: PDF 텍스트에는 LaTeX 원문이 없어서 원본의 `$...$` 정규식 방식으로는 추출되지 않습니다
- 인용 추출: 원본에 구현이 없었습니다. `citations` 테이블 구조만 남겨 두었습니다
- 분석 함수(섹션 9): 존재하지 않는 컬럼을 조회하고 있어 제외했습니다

## 비용 참고

`text-embedding-3-small` 기준으로 논문 1편(본문 포함)에 대략 1~2만 토큰이 들어가므로,
100편을 PDF까지 처리해도 비용은 아주 작습니다. 최신 가격은 OpenAI 가격 페이지를 확인하세요.

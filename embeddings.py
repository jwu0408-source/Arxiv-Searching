"""OpenAI 임베딩 (SentenceTransformer 대체)"""
import logging
import time
from typing import List

import numpy as np
import tiktoken
from openai import OpenAI, RateLimitError, APIError

from config import EMBED_DIM, EMBED_MODEL, OPENAI_API_KEY

logger = logging.getLogger(__name__)

MAX_TOKENS_PER_INPUT = 8000   # 모델 한도 8191 토큰보다 약간 작게
BATCH_SIZE = 100              # 한 번의 API 호출에 보낼 텍스트 수

_client = None
_enc = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY 가 없습니다. .env 파일을 확인하세요.")
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def _get_encoder():
    """tiktoken 토크나이저 (처음 한 번 인터넷에서 내려받음). 실패하면 None."""
    global _enc
    if _enc is None:
        try:
            _enc = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            logger.warning(f"tiktoken 로드 실패, 글자 수 기준으로 자릅니다: {e}")
            _enc = False
    return _enc or None


def _clean(text: str) -> str:
    """NUL 문자 제거, 빈 문자열 방지, 토큰 한도에 맞게 자르기"""
    text = (text or "").replace("\x00", "").strip() or " "
    enc = _get_encoder()
    if enc is None:
        return text[:MAX_TOKENS_PER_INPUT * 3]   # 대략 1토큰 ≈ 3~4글자
    tokens = enc.encode(text)
    if len(tokens) > MAX_TOKENS_PER_INPUT:
        text = enc.decode(tokens[:MAX_TOKENS_PER_INPUT])
    return text


def embed_texts(texts: List[str]) -> List[np.ndarray]:
    """여러 텍스트를 배치로 임베딩합니다. 입력 순서대로 결과를 돌려줍니다."""
    results: List[np.ndarray] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = [_clean(t) for t in texts[start:start + BATCH_SIZE]]
        for attempt in range(5):
            try:
                kwargs = {"model": EMBED_MODEL, "input": batch}
                # text-embedding-3-large 를 쓰면서 1536차원으로 줄일 때 사용
                if EMBED_MODEL.startswith("text-embedding-3"):
                    kwargs["dimensions"] = EMBED_DIM
                resp = _get_client().embeddings.create(**kwargs)
                break
            except (RateLimitError, APIError) as e:
                wait = 2 ** attempt
                logger.warning(f"OpenAI 오류, {wait}초 후 재시도: {e}")
                time.sleep(wait)
        else:
            raise RuntimeError("OpenAI 임베딩 요청이 계속 실패했습니다")

        data = sorted(resp.data, key=lambda d: d.index)
        results.extend(np.array(d.embedding, dtype=np.float32) for d in data)
    return results


def embed_text(text: str) -> np.ndarray:
    return embed_texts([text])[0]

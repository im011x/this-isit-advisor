"""BM25·Mock 임베더 공용 토크나이저 (tokenizer.py).

- kiwi : kiwipiepy 형태소 분석(명사·외국어·숫자) + 영문 약어 정규식
- regex: 외부 패키지 없이 동작하는 결정론적 토큰화(어절 + 조사 제거 + 한글 글자 bigram)
환경변수 ADVISOR_TOKENIZER=auto|kiwi|regex 로 고정할 수 있다(테스트는 regex 권장).
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Callable, NamedTuple

_WORD_RE = re.compile(r"[가-힣]+|[a-z0-9]+(?:[-.][a-z0-9]+)*")
_PARTICLES = (
    "으로는", "에서는", "이라도", "인가요", "인지요", "으로", "에서", "에게", "까지", "부터", "이나",
    "이다", "나요", "은요", "는요", "이요", "는", "은", "이", "가", "을", "를", "의", "에", "도",
    "와", "과", "로", "요",
)
_KIWI_TAGS = {"NNG", "NNP", "SL", "SN", "XR", "SH"}


def _strip_particle(word: str) -> str:
    for particle in _PARTICLES:
        if word.endswith(particle) and len(word) - len(particle) >= 2:
            return word[: -len(particle)]
    return word


def regex_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if re.match(r"[가-힣]", word):
            stem = _strip_particle(word)
            if len(stem) >= 2:
                tokens.append(stem)
            if len(stem) >= 3:
                tokens.extend(stem[i:i + 2] for i in range(len(stem) - 1))
        elif len(word) >= 2 or word.isdigit():
            tokens.append(word)
    return tokens


class Morpheme(NamedTuple):
    form: str
    tag: str
    start: int
    end: int


@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


@lru_cache(maxsize=4096)
def morphemes(text: str) -> tuple[Morpheme, ...] | None:
    """형태소와 원문 위치. kiwipiepy가 없으면 None (용어 매칭·의미 검색이 정규식 규칙으로 대체)."""
    try:
        return tuple(Morpheme(t.form, t.tag, t.start, t.start + t.len) for t in _kiwi().tokenize(text))
    except ImportError:
        return None


class _KiwiTokenizer:
    name = "kiwi"

    def __init__(self) -> None:
        self._kiwi = _kiwi()

    def __call__(self, text: str) -> list[str]:
        tokens: list[str] = []
        for tok in self._kiwi.tokenize(text):
            if tok.tag in _KIWI_TAGS:
                form = tok.form.lower()
                if len(form) >= 2 or form.isdigit():
                    tokens.append(form)
        tokens.extend(w for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in tokens)
        return tokens


class _RegexTokenizer:
    name = "regex"

    def __call__(self, text: str) -> list[str]:
        return regex_tokens(text)


_CACHE: dict[str, Callable[[str], list[str]]] = {}


def get_tokenizer(name: str | None = None):
    """요청한 토크나이저를 반환한다. kiwi를 못 쓰면 regex로 대체한다."""
    requested = (name or os.environ.get("ADVISOR_TOKENIZER", "auto")).lower()
    if requested in _CACHE:
        return _CACHE[requested]
    tokenizer: Callable[[str], list[str]]
    if requested in ("auto", "kiwi"):
        try:
            tokenizer = _KiwiTokenizer()
        except Exception:
            if requested == "kiwi":
                raise
            tokenizer = _RegexTokenizer()
    else:
        tokenizer = _RegexTokenizer()
    _CACHE[requested] = tokenizer
    _CACHE[tokenizer.name] = tokenizer
    return tokenizer

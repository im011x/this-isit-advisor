"""Short-lived, owner-bound conversations for the single-worker pilot."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException


@dataclass
class Dialogue:
    topics: list[str] = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    count: int = 0
    brief_votes: int = 0
    mode: str = "auto"

    def ask(self, kind, prompt, options, **state):
        if len(self.pending) >= 12:
            self.pending.pop(next(iter(self.pending)))
        key = uuid4().hex
        public = dict(id=key, kind=kind, prompt=prompt, options=options)
        self.pending[key] = dict(public=public, expires=monotonic() + 600, **state)
        return public

    def consume(self, key, choice):
        entry = self.pending.get(key)
        if not entry or entry["expires"] <= monotonic() or choice not in entry["public"]["options"]:
            raise HTTPException(409, "만료되었거나 유효하지 않은 선택입니다. 다시 질문해 주세요.")
        return self.pending.pop(key)


@dataclass
class Session:
    owner: str
    dialogue: Dialogue = field(default_factory=Dialogue)
    lock: Lock = field(default_factory=Lock)
    cache: OrderedDict = field(default_factory=OrderedDict)
    seen: set = field(default_factory=set)
    expires: float = field(default_factory=lambda: monotonic() + 1800)
    closed: bool = False

    def run(self, req, execute):
        with self.lock:
            if self.closed or self.expires <= monotonic():
                raise HTTPException(409, "대화가 만료되었습니다.")
            key = req.request_id
            fingerprint = req.model_dump(exclude={"username", "role"})
            if not key:
                raise HTTPException(422, "요청 번호가 필요합니다.")
            if key in self.seen:
                if key not in self.cache or self.cache[key][0] != fingerprint:
                    raise HTTPException(409, "이미 사용한 요청 번호입니다.")
                return self.cache[key][1], False
            if len(self.seen) >= 1000:
                raise HTTPException(409, "새 대화를 시작해 주세요.")
            draft = deepcopy(self.dialogue)
            result = execute(draft)
            self.dialogue = draft
            self.expires = monotonic() + 1800
            self.cache[key] = (fingerprint, result)
            self.seen.add(key)
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
            return result, True


_sessions = {}
_guard = Lock()


def create(owner):
    with _guard:
        for key, session in list(_sessions.items()):
            if session.expires <= monotonic() and not session.lock.locked():
                del _sessions[key]
        if len(_sessions) >= 256:
            raise HTTPException(503, "대화 세션이 가득 찼습니다.")
        key = uuid4().hex
        _sessions[key] = Session(owner)
        return key


def lookup(key, owner, close=False):
    with _guard:
        session = _sessions.get(key)
        if not session or session.owner != owner:
            raise HTTPException(404, "대화를 찾을 수 없습니다.")
        if close:
            with session.lock:
                session.closed = True
                del _sessions[key]
        return session

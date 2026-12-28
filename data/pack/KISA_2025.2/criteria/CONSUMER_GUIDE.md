# 판정기준 청크 사용 가이드 (pack을 읽는 AI·BuildDB용)

> **자동 생성 문서입니다. 직접 고치지 마세요.** `publish-criteria`가 판정기준표를 내보낼 때마다 다시 씁니다.
> pack: `KISA_2025.2` · 현재 버전: `v1.1` · 내보낸 시각: `2026-12-28T08:53:03.780258+00:00`

이 문서는 판정기준 청크를 벡터 DB에 넣고 검색·인용하는 쪽이 지켜야 할 **파일 계약**입니다.

## 0. 요약

| 항목 | 값 |
|---|---|
| 현재 버전 | `v1.1` |
| 기준 청크 | 74개 (기준 1개 = 청크 1개) — `criteria/criteria_chunks_v1.1.jsonl` |
| 원문 청크 | 304개 — `rag_chunks.jsonl` |
| 용어 사전 | 853개 (1순위 398 · 2순위 확인 455 / 해당 802 · 제외 51) — `criteria/criteria_terms_v1.1.jsonl` |
| 근거 코드 사전 | 299개 — `evidence_catalog.json` |
| 근거 등급 | 현행 70, 현행+참고 4 |
| 판정 분류 | IT만 (IS=N) 22, IT 보류, IS=N 9, IS (IT·IS 모두 Y) 17, IT=Y, IS=보류 4, IT·IS 보류 1, 해당없음 (EX) 21 |
| 검토 | Opus 5.5 (사용자 위임), Opus 5.6 (사용자 위임) · 2026-12-27, 2026-12-28 |
| 청크 파일 SHA-256 | `ce8c07999cec1d12116d74faea9af4c17e7dde5b389d427fedbad99fadb65e86` |
| 사람용 확정본 | `criteria/판정기준표_v1.1.xlsx` (읽기용 사본) |

## 1. 파일 찾는 순서 (파일 이름을 코드에 적지 말 것)

```python
m = json.load(open(PACK / "manifest.json", encoding="utf-8"))
cur = m["criteria"]["current_version"]
rel = next(r for r in m["criteria"]["releases"] if r["version"] == cur)
chunks_path = PACK / rel["chunks"]            # 기준 청크 (JSON Lines, UTF-8, 줄바꿈 \n)
assert sha256(chunks_path) == rel["chunks_sha256"]   # 다르면 적재 중단
```

## 2. 반드시 지킬 것

1. **pack 파일은 읽기만 합니다.** pack 안의 파일을 고치거나 새 파일을 쓰지 않습니다.
2. **임베딩은 `text`만** 합니다. `text`는 그 기준만 읽어도 판단할 수 있게 쓴 본문이라 더 자르지 않습니다.
3. **벡터 ID = `chunk_id`** 로 upsert합니다. 버전이 바뀌면 `doc_type == "judgment_rule"`이면서 `version != current_version`인 벡터를 지웁니다.
4. **인용 구분**: `doc_type == "judgment_rule"`은 **"자체 기준"**으로 표시합니다. 공식 문서(가이드라인·FAQ)와 같은 무게로 제시하지 않습니다.
5. **근거를 함께 보여 줍니다**: 기준 청크를 인용할 때는 `evd_codes`로 이어진 원문 청크를 같이 제시합니다. **코드 없는 근거는 인용하지 않습니다.**
6. **`reference_evd_codes`(실무교육, `legal_status=reference`)는 "참고"로만** 씁니다. 확정 근거로 단정하지 않습니다.
7. **검토자 표시**: 현재 검토자는 `Opus 5.5 (사용자 위임), Opus 5.6 (사용자 위임)`입니다. 화면에 검토 상태를 보여 줄 때 이 값을 그대로 씁니다.
8. **로컬 임베딩 모델만** 씁니다(외부 API로 보내지 않음).

## 3. 청크 필드

공통 필드는 `docs/domain/rag-corpus-manifest.md` §3 스키마를 따릅니다. 벡터 DB(예: Chroma)는 메타데이터로 문자열·숫자·참/거짓만 받으므로 목록은 문자열로 바꿉니다.

| 필드 | 타입 | 쓰임 | 벡터 DB에 넣는 법 |
|---|---|---|---|
| `chunk_id` | str | 벡터 ID | ID로 사용 (upsert 키) |
| `text` | str | **임베딩 대상** | documents로 사용. 더 자르지 않음 |
| `doc_id` | str | 필터 | 그대로 |
| `doc_type` | str (`judgment_rule`) | 필터 (자체 기준 구분) | 그대로 |
| `legal_status` | null | 자체 기준이라 항상 null | 빼거나 빈 문자열 |
| `criterion_id / criterion_name` | str | 필터·표시 | 그대로 |
| `version` | str | 필터 (옛 버전 삭제) | 그대로 |
| `category` | str | 필터 (판정 분류) | 그대로 |
| `it_judgment / is_judgment` | str (Y/N/P) | 필터 | 그대로 |
| `default_it / default_is` | str 또는 null | 표시 (증빙 없을 때 기본값) | 값이 있을 때만 |
| `condition` | str 또는 null | 표시 (확인조건) | 값이 있을 때만 |
| `invest_item / target` | str | 필터 | 그대로 |
| `evidence_grade` | str (현행 / 현행+참고) | 필터·표시 | 그대로 |
| `hitl_status / hitl_reviewer / hitl_reviewed_at` | str | 필터·표시 (검토 상태) | 그대로 |
| `evd_codes` | list[str] | **원문 청크 잇기** (확정 근거) | `;`로 이어 붙인 문자열 |
| `reference_evd_codes` | list[str] | 참고 근거(실무교육). 확정 근거 아님 | `;`로 이어 붙인 문자열 |
| `keywords / exclude_keywords` | list[str] | 키워드 검색(BM25)·제외 판단 | `;`로 이어 붙인 문자열 |
| `accounts / co_conditions` | list[str] | 표시·필터 | `;`로 이어 붙인 문자열 |
| `evidence` | list[object] | 근거별 출처(문서·쪽·법적 지위·링크) | 넣지 않음. 필요하면 evidence_catalog.json에서 조회 |
| `note / source_doc / source_loc` | str 또는 null | 표시 | 값이 있을 때만 |

## 4. 원문과 잇기

| 기준 청크 | → | 찾을 곳 | 키 |
|---|---|---|---|
| `evd_codes[*]` | → | `rag_chunks.jsonl` (원문 청크) | `evd_code` |
| `evd_codes[*]`, `reference_evd_codes[*]` | → | `evidence_catalog.json` (출처·법적 지위) | `evd_code` |

- 원문 청크도 `doc_type`·`legal_status`를 가집니다. **공식 근거만** 찾을 때는 `legal_status == "current"`(가이드라인·FAQ)로 거르고, `judgment_rule`은 뺍니다.
- 한 컬렉션에 두든 둘로 나누든 위 규칙은 같습니다.

## 4-1. 용어 사전 (`criteria/criteria_terms_v1.1.jsonl`)

판정기준표의 용어를 **용어 1개 = 1줄**로 담은 사전입니다(`doc_type = "dictionary"`). **임베딩하지 않고 정확히 맞춰 보는 용도**입니다.

- 들어 있는 것: 1순위(가이드라인·FAQ 원문 용어) 전부 + 2순위 중 `확인`된 것만. 검증 안 된 초안·미분류 용어는 없습니다.
- 기준 청크의 `keywords`·`exclude_keywords`와 **같은 집합**입니다(내보낼 때 점검). 차이는 용어마다 출처가 붙어 있다는 것입니다.
- 같은 용어가 여러 기준에 걸릴 수 있습니다(현재 15건). 그때는 **걸린 기준을 모두** 후보로 올리고, 확인조건·계정과목으로 고릅니다.

**쓰는 순서 (권장)**

1. 질문에서 용어를 뽑아 `term_norm`(공백 제거·영문 소문자)으로 정확히 찾습니다. 한국어는 형태소 분석 후 명사로도 찾습니다.
2. 찾으면 그 `criterion_id`의 기준 청크(`CRIT-…-<기준ID>`)를 바로 가져옵니다. `polarity = "exclude"`면 그 기준에서 **제외하는 용어**라는 뜻입니다.
3. 못 찾으면 벡터 검색(원문·기준 청크)으로 넘어갑니다. 키워드 검색(BM25)에도 이 사전을 씁니다.
4. 답에서 용어의 출처를 보여 줄 때는 `grade`·`status`를 함께 표시합니다(1순위 = 원문 용어, 2순위 = 외부 출처에서 확인한 용어).

| 필드 | 뜻 |
|---|---|
| `term_key` | 고유 키 `기준ID|include또는exclude|용어` |
| `term / term_norm` | 용어 / 정확 일치용 정규형(공백 제거·영문 소문자) |
| `polarity` | `include`(이 기준에 해당) / `exclude`(이 기준에서 제외) |
| `grade / status` | 1 = 가이드라인·FAQ 원문 용어(`원문`) / 2 = 외부 출처 용어 중 검토로 `확인`된 것 |
| `criterion_id / criterion_name / category` | 연결된 판정기준과 그 판정 분류 |
| `it_judgment / is_judgment` | 연결된 기준의 IT·IS 판정(Y/N/P). 최종 판정은 기준 청크의 확인조건까지 보고 내린다 |
| `source_kind / source_doc / source_loc` | 용어의 출처(예: 가이드라인 쪽, 조달청 물품분류 코드) |
| `term_type / mapped_primary_term` | 2순위 용어의 유형 / 대응하는 1순위 용어 |
| `original_check / note` | 1순위 원문 확인 여부 / 비고 |
| `doc_type / version / pack_id` | `dictionary` / 판정기준표 버전 / pack ID |

## 5. 완료 기준 (BuildDB를 다 만들었는지 확인)

- [ ] 청크 파일 해시가 manifest의 `chunks_sha256`과 같다.
- [ ] 기준 청크 **74개**가 들어갔고 ID가 모두 다르다. (원문 청크를 같이 넣었다면 304개)
- [ ] 같은 명령을 두 번 돌려도 개수가 늘지 않는다(upsert).
- [ ] 시험 질문 **"AEO 비용은 IT·IS 투자에 포함되나요?"** → `EX-017`(IT·IS와 무관한 인증(환경·안전 등))이 상위 3개 안에 나오고, `EVD-FAQ-2025-Q076` 원문이 함께 제시된다.
- [ ] "공식 근거만" 필터로 검색하면 `judgment_rule`이 하나도 나오지 않는다.
- [ ] 용어 사전 **853개**를 읽어 들였고(해시는 manifest의 `terms_sha256`과 같음), `"AEO"`를 찾으면 `EX-017`(해당)가 나온다.
- [ ] 답변에서 기준은 "자체 기준", 원문은 문서명·쪽(문항)·EVD 코드로 구분돼 보인다.

## 6. 시작 문장 (BuildDB 담당 AI에게 복사해서 사용)

```
작업 폴더는 apps/advisor 야. apps/advisor/AGENTS.md를 먼저 읽고 규칙을 지켜줘.
그다음 shared/standard_packs/KISA_2025.2/criteria/CONSUMER_GUIDE.md를 끝까지 읽고,
그 파일 계약대로 build_db/BuildDB.py가 판정기준 청크(74개)와 원문 청크(304개)를
로컬 임베딩 모델로 벡터 DB에 넣고, 용어 사전(853개)은 임베딩 없이 정확 일치 검색용으로 적재하게 만들어줘.
pack 파일은 읽기만 하고,
가이드 5절 완료 기준을 테스트로 확인해줘. 먼저 계획(임베딩 모델 후보 포함)부터 알려줘.
```

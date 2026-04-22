# AgeMem-noRL 재현 실험 결과 리포트

**논문:** Agentic Memory — Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents ([arXiv 2601.01885](https://arxiv.org/abs/2601.01885), Yu et al., 2026.01)
**재현 범위:** AgeMem-noRL 변형 (RL 제외, tool interface + 프롬프팅만). OpenAI 모델 및 Upstage Solar로 Qwen 백본 대체.
**평가 기준:** HotpotQA (distractor subset, validation split) 첫 100개 샘플

---

## 1. 실험 설정

### 1.1 Pipeline (논문 3.1–3.3절 구현)
- **상태**: `s_t = (C_t, M_t, T)` — STM 컨텍스트 / LTM 저장소 / 태스크 명세
- **툴 6종** (논문 Table 1):
  - LTM: `add_memory` · `update_memory` · `delete_memory`
  - STM: `retrieve_memory` · `summarize_context` · `filter_context`
- **3-stage trajectory** (curriculum):
  1. **LTM construction** — supporting facts 주입, salient fact를 LTM에 저장
  2. **STM control** — distractor 주입 + `stm.clear()`로 **context reset** (정보 누출 방지)
  3. **Integrated reasoning** — 질의 제시, LTM retrieval → 답변
- **`max_iter` = 8** per stage

### 1.2 Baseline
- `no_memory`: 모든 paragraph를 단일 프롬프트로 stuff, tool 없음, 단발 QA

### 1.3 모델 조합 (4-way)
| Agent backbone | Judge |
|---|---|
| `gpt-5.4-mini` (OpenAI) | `gpt-5.4` (OpenAI) |
| `solar-pro3` (Upstage, 102B MoE / 12B active) | `gpt-5.4` (OpenAI) — **cross-family 평가로 self-preference bias 제거** |

Judge 전 runs 동일: `gpt-5.4` (temperature 0.0, JSON 강제).

### 1.4 데이터

**HotpotQA distractor validation** (HuggingFace `hotpot_qa`):
- 전체 7,405 샘플 중 **첫 100개**만 사용
- 각 샘플은 question / gold answer / 10 paragraphs / supporting facts로 구성
- **Stage 1 material** = supporting paragraphs만 추출
- **Stage 2 material** = 나머지 distractor paragraphs

#### 샘플 예시 (id `5a8c7595554299585d9e36b6`)
```
Question: What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?
Gold answer: Chief of Protocol

Stage 1 material (supporting):
- Kiss and Tell: 1945 American comedy film ... Shirley Temple plays Corliss Archer ...
- Shirley Temple: American actress ... served as US Ambassador to Ghana and Czechoslovakia, Chief of Protocol of the United States ...

Stage 2 material (distractors, 8 paragraphs):
- Meet Corliss Archer: CBS radio series ...
- A Kiss for Corliss: 1949 American comedy ...
- ... (unrelated)
```

---

## 2. 결과 — 4-way 비교표

| # | Agent | Method | N | LLM-J | MQ | Prompt tok | Tool calls | Latency/sample (s) | Total time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `gpt-5.4-mini` | agemem | 100 | **0.923** | 0.894 | 9,041 | 5.73 | 9.48 | 948.0 |
| 2 | `gpt-5.4-mini` | no_memory | 100 | **0.921** | 0.000 | 1,270 | 0.00 | 2.22 | 221.9 |
| 3 | `solar-pro3` | agemem | 100 | **0.887** | 0.888 | 18,947 | 8.50 | 987.35 * | 98,734.7 * |
| 4 | `solar-pro3` | no_memory | 100 | **0.800** | 0.000 | 1,386 | 0.00 | 4.49 | 448.8 |

> \* solar-pro3 / agemem은 실행 중 네트워크 중단으로 resume 진행. latency 값은 대기 시간 포함 → **참고용**. 총 elapsed는 신뢰하지 말 것. 토큰·품질 지표는 유효.

### 2.1 시각화

#### LLM-as-Judge 정확도
![LLM-J](results/figures/compare_llm_j.png)

#### Memory Quality (저장된 LTM의 supporting fact 대비 token overlap)
![MQ](results/figures/mq.png)

#### Token 사용량
![Tokens](results/figures/token_efficiency.png)

#### Tool 호출 분포
![Tools](results/figures/tool_usage.png)

#### End-to-end Latency
![Latency](results/figures/latency.png)

---

## 3. 핵심 발견

### 3.1 AgeMem-noRL의 효용은 agent 강도에 **역비례**
| Agent | no_memory → agemem | Δ |
|---|---|---|
| gpt-5.4-mini | 0.921 → 0.923 | **+0.2pp** (노이즈) |
| solar-pro3 | 0.800 → 0.887 | **+8.7pp** (유의미) |

- **gpt-5.4-mini**: baseline이 이미 0.92로 천장 가까이 → memory pipeline이 개선할 여지 거의 없음
- **solar-pro3**: baseline 0.80으로 여유가 있고, 구조화된 memory/stage가 format 준수·정확성 모두 올림

이는 논문이 주장한 "RL 기여분 +8.53pp (Qwen2.5-7B)" 와 일관. RL 없이도, **약한 agent에서는** structured memory pipeline만으로 큰 향상을 얻을 수 있음을 시사.

### 3.2 Token 비용 트레이드오프
- gpt+agemem: baseline 대비 **prompt 7배** (1,270 → 9,041)
- solar+agemem: baseline 대비 **prompt 14배, completion 15배** (1,386 → 18,947 / 382 → 5,708)
- Solar는 instruction-following이 약해 tool 루프에서 더 verbose하게 돎 → max_iter(8) 소진 빈도 높음

gpt-5.4-mini에서는 agemem이 비용만 늘고 품질 이득 없으므로 **ROI 음수**.

### 3.3 Solar no_memory의 포맷 실패
`solar-pro3 / no_memory`의 원시 prediction에서 관찰된 패턴:
- **Example 2** (Shirley Temple 정부 직책): 답 대신 고민 과정을 줄줄이 출력 (987 completion tokens의 meta-talk). Judge 0.00.
- **Example 3** (Animorphs): `'" on the last line.'` — 시스템 프롬프트 일부를 답으로 착각.

같은 질문에 `solar-pro3 / agemem`은 정답 출력. **3-stage 분할 + 툴 인터페이스가 Solar의 format discipline을 끌어올리는 부수 효과.** 이 부분은 논문이 명시하지 않은 흥미로운 side-effect.

### 3.4 Memory Quality 수치
- gpt+agemem: 0.894, solar+agemem: 0.888
- 두 agent 모두 supporting fact를 LTM에 거의 그대로 복사하는 경향
- 본 MQ는 **token overlap proxy**. 논문의 LLM-based MQ와 직접 비교 불가
- 논문 Qwen2.5-7B AgeMem MQ = 0.533 / Qwen3-4B = 0.605 (LLM judge 기반)

---

## 4. 한계 · 캐비엣

1. **n=100** — 통계적으로 중간 수준. 신뢰구간 ±4pp 정도 감안 필요. gpt-5.4-mini의 +0.2pp는 명백히 노이즈 범위.
2. **HotpotQA만 평가** — 논문은 5-benchmark. ALFWorld / SciWorld / BabyAI / PDDL은 embodied·planning 환경으로 세팅 복잡. HotpotQA 단일로는 일반화 주장 어려움.
3. **Judge는 gpt-5.4로 고정** — Solar 평가 시 cross-family라 self-preference bias 없지만, gpt 평가 시 same-family(mini vs full) 근친성은 남음. 다만 완전히 다른 모델이라 위험은 제한적.
4. **MQ metric이 proxy** — LLM-judge 기반 MQ로 교체 시 수치가 크게 바뀔 수 있음.
5. **Solar+agemem latency 신뢰 불가** — 중간 네트워크 중단 + resume → 실측 아님. prompt·completion·tool count 지표는 유효.
6. **max_iter=8 설정** — 논문 미지정 항목, 구현 시 기본값으로 8 고정. gpt-5.4-mini는 평균 5.73회로 여유, solar-pro3은 8.50회로 **max 자주 도달**. 같은 값이라도 `DONE`/`ANSWER:` 순응도 차이 때문에 모델별 budget이 사실상 다르게 작동 → 공정성 비대칭. Iteration 조기 종료 시 Solar 성능이 더 하락할 가능성.
7. **AgeMem-noRL 변형만** — 논문의 핵심 기여(step-wise GRPO로 얻는 +8.5pp)는 본 실험 범위 밖.

---

## 5. 발표 핵심 메시지 (요약)

1. **AgeMem은 "약한 agent 구제기"** — 강한 모델에선 이득 없음, 약한 모델에선 +8.7pp.
2. **구조가 format discipline을 끌어올림** — Solar no_memory의 포맷 붕괴 → Solar agemem에서 해결.
3. **비용 분석 필수** — gpt-5.4-mini에서 agemem은 7배 prompt cost를 쓰고 0.2pp만 올림 → production 비추.
4. **논문 숫자와의 gap** — 논문의 noRL ablation Qwen2.5-7B 33.4% → gpt-5.4-mini 92.3%, Qwen3-4B 45.6% → solar-pro3 88.7%. **백본 강도가 모든 결과를 지배** → 논문이 백본 의존성을 더 논의했어야 함.

---

## 6. 부록 — 재현 방법

```bash
# 설치
uv sync --extra dev
cp .env.example .env  # OPENAI_API_KEY, UPSTAGE_API_KEY 설정

# 실행 (각 ~100샘플)
uv run agemem-eval --method no_memory --n-samples 100 --agent-model gpt-5.4-mini --out results/run100_no_memory.jsonl
uv run agemem-eval --method agemem    --n-samples 100 --agent-model gpt-5.4-mini --out results/run100_agemem.jsonl
uv run agemem-eval --method no_memory --n-samples 100 --agent-model solar-pro3   --out results/run100_solar_no_memory.jsonl
uv run agemem-eval --method agemem    --n-samples 100 --agent-model solar-pro3   --out results/run100_solar_agemem.jsonl --resume

# 분석 및 시각화
uv run python scripts/analyze_results.py
```

결과 파일:
- `results/run100_*.jsonl` — 샘플별 prediction / tool count / token usage
- `results/*.summary.json` — 런별 집계
- `results/summary_table.md` — 비교표
- `results/figures/*.png` — 5개 차트
- `results/examples.md` — 3개 샘플 4-way 비교

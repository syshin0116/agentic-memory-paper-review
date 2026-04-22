# Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents

> arXiv 2601.01885 · Yi Yu, Liuyi Yao, Yuexiang Xie, Qingquan Tan, Jiaqi Feng, Yaliang Li, Libing Wu · Alibaba Group + Wuhan University · 2026.01.05

---

## 목차

**논문**
1. 업계 현황 — 현재 어떻게 쓰는가
2. 문제 정의 — 세 가지 한계
3. Method — Tool Interface + 3-Stage
4. Method — Step-wise GRPO + Reward

**실험**
5. Experiments
6. Ablation

**리뷰 + 재현**
7. 리뷰 + 재현 관점
8. **재현 실험 결과 (OpenAI · Upstage Solar)**

**토론**
9. Q&A

---

## 1. 업계 현황 — 현재 어떻게 쓰는가

### 1.1 한 줄 요약
> LTM/STM을 분리된 휴리스틱 모듈로 다루던 기존 방식을, **에이전트 정책 자체에 tool-action으로 통합**하고, **step-wise GRPO**로 end-to-end 학습. 논문은 이 방향을 "largely unexplored"라고 표현 (엄밀한 first claim은 아님 — Memory-R1 등 RL+memory 선행 존재).

### 1.2 현재 업계가 쓰는 방식

| 계열 | 대표 | LTM 결정 주체 | STM 처리 | RL 학습 |
|---|---|---|---|---|
| Trigger-based LTM | LangMem, Mem0, Mem0^g, Zep | 사전 정의 규칙 | sliding window / 요약 / RAG 등 휴리스틱 | ✗ |
| Agent-based LTM | A-Mem | 별도 Memory Manager LLM | 휴리스틱 (대개 RAG) | ✗ |
| RL for memory | Memory-R1 | 정책 일부 | static | △ (단일 메모리만) |
| **AgeMem** | — | **본체 정책 (tool)** | **본체 정책 (tool)** | **✓ step-wise GRPO** |

> 세 방식 모두 **메모리 관리가 본체 agent와 분리**되어 있음 → 다음 섹션에서 이 구조의 세 가지 한계를 본다.

---

## 2. 문제 정의 — 기존 구조의 세 가지 한계

앞서 본 방식들에는 근본적으로 세 가지 문제가 있습니다.

- **C1 Functional Heterogeneity Coordination** — LTM(저장) vs STM(검색·압축·필터)의 역할 차이를 단일 메커니즘으로 조율
- **C2 Training Paradigm Mismatch** — 기존 RL은 continuous trajectory + stable reward 가정 / 메모리 연산은 fragmented & discontinuous
- **C3 Practical Deployment Constraints** — Memory Manager LLM 같은 외부 expert 의존 제거 필요

> 핵심 메시지: 휴리스틱 메모리 파이프라인을 RL로 대체하자는 시도. Tool-use RL의 한 갈래.

---

## 3. Method — Tool Interface + 3-Stage

### 3.1 Problem Formulation
- State: `s_t = (C_t, M_t, T)` — 컨텍스트 / LTM 스토어 / task spec
- Hybrid action space: **언어 생성 + 메모리 tool 호출**
- Trajectory reward: `R(τ) = Σ wᵢ·Rᵢ(τ) + P_penalty`, 목적 `θ* = argmax E[R(τ)]`

### 3.2 Memory Tool Interface (Table 1)
| Tool | Target | Function |
|---|---|---|
| ADD / UPDATE / DELETE | LTM | M_t에 쓰기·수정·삭제 |
| RETRIEVE | STM | M_t → C_t 로 가져오기 |
| SUMMARY | STM | C_t 안 segment 요약 |
| FILTER | STM | C_t 안 무관 segment 제거 |

> **설계 포인트**: 6개 tool로 LTM/STM 전체 lifecycle을 커버. Tool 추가/교체로 확장 가능 (Limitation에서 future work으로 언급).

### 3.3 Three-Stage Progressive Trajectory

![Three-stage trajectory](assets/fig_three_stage.png)

하나의 trajectory를 `τ = (τ⁽¹⁾, τ⁽²⁾, τ⁽³⁾)` 세 단계로 분할 — **curriculum learning**

| Stage | 목적 | 입력 | C_t | M_t | 주요 tool |
|---|---|---|---|---|---|
| 1. LTM Construction | 저장 능력 학습 | casual conversation + I_q | natural | 누적 | ADD/UPDATE/DELETE (Algo 3는 RETRIEVE도 사용) |
| 2. STM Control | distractor 하 context 관리 | distractor 주입 | **reset** | 유지 | RETRIEVE/SUMMARY/FILTER |
| 3. Integrated | 실제 task 풀기 | formal query q | 누적 | 유지 | 전체 |

**핵심 설계 결정**:
- `M_t`는 단계 간 **유지** → Stage 1에서 저장한 지식이 Stage 3 추론에 영향
- `C_t`는 Stage 1→2 사이 **리셋** → residual context로 task를 풀지 못하게 막아 **LTM 검색을 강제**
- 이 비대칭이 unified policy 학습의 핵심 트릭

### 3.4 정리
- 휴리스틱 → tool action으로 추상화
- Stage별로 capability를 점진 학습 (저장 → 컨텍스트 관리 → 통합 추론)
- Information leakage 차단을 위한 context reset

---

## 4. Method — Step-wise GRPO + Reward

### 4.1 GRPO 빠른 복습
- PPO와 달리 **value function 없음**, group-relative advantage 사용
- K개 rollout 샘플 → group 내 정규화: `A = (r − μ_G) / σ_G`
- KL penalty로 reference policy와의 거리 제어

### 4.2 Step-wise Broadcast

**문제** (C2 재진술): 메모리 연산은 sparse·discontinuous reward
- task reward는 trajectory 끝에만 부여
- 중간의 ADD/RETRIEVE 같은 메모리 연산에는 직접 신호 없음
- 3-stage 분할로 더 fragmented

**해법 (Eq. 5)**:
```
A_T^(k,q) = (r_T^(k,q) − μ_Gq) / (σ_Gq + ε)        # 마지막 step에만 advantage 계산
A_t^(k,q) = A_T^(k,q)   for all t < T              # 모든 이전 step에 동일하게 broadcast
```

> **포인트**: 별도의 step-wise reward model 없이, **terminal reward를 모든 step에 균등 분배**해서 long-range credit assignment 시도. value function 없이도 meta-action(메모리 연산)에 학습 신호 전달 가능.

> **토론 거리**: 이게 정말 적절한 credit assignment인가? Stage 1의 ADD가 실패한 task와 항상 음의 신호로 연결되는 건 noise가 크지 않을까? (→ 7장 비판)

**최종 Objective (Eq. 6)**:
```
J(θ) = E[ ρ_t·A_t − β·D_KL(π_θ ‖ π_ref) ]
```

### 4.3 Reward Function Design

`R(τ) = w⊤R + P_penalty` — 핵심 메시지는 "**수동 튜닝 없음**". 단 본문 4.1은 `w=1.0`, Appendix C.4는 `w=1/3`로 **표기 불일치** (penalty 항이 있어 절대 스케일이 완전히 무의미하다고 단정하긴 어려움).

| 컴포넌트 | 측정 대상 | 구성 |
|---|---|---|
| **R_task** (Eq.17) | 최종 답 정확도 | Qwen-Max judge `S_judge ∈ [0,1]`, 무답 시 `P_no_answer = -1.0` |
| **R_context** (Eq.18) | STM 품질, α=1/3 | (i) compression `1 − T_used/T_max` (ii) preventive (overflow 전 tool 호출) (iii) preservation (질의 핵심 토큰 유지) |
| **R_memory** (Eq.22) | LTM 품질, β=1/3 | (i) **R_storage = N_high_quality / N_total** (ii) maintenance (update/delete 발생 여부) (iii) Qwen-Max 기반 semantic relevance |
| **P_penalty** | 안전장치 | rounds 초과 -1, token overflow -0.5 |

> **⚠️ 짚고 넘어갈 점**: `R_storage` (Eq.23)는 Stage 1 저장 품질을 **미래의 query `q`와 정답 `A_q`로 판정** (hindsight supervision). 이 서술이 본문 3.3 ("Stage 1에서 q는 아직 드러나지 않았다") 및 Algorithm 3 line 6 (`s_t = (C, M, q)` — state에 q 포함)과 **논문 내부에서 일관되지 않음**. 자세한 비판은 7장에서.

### 4.4 한 줄 정리
**Tool action + step-wise GRPO + composite reward** 세 가지가 AgeMem의 학습 레시피.

---

## 5. Experiments

### 5.1 셋업
- **벤치마크 5종**: ALFWorld(embodied), SciWorld(embodied), PDDL(planning), BabyAI(embodied), HotpotQA(QA)
- **백본**: Qwen2.5-7B-Instruct, Qwen3-4B-Instruct
- **학습**: HotpotQA train만 → 나머지 4개는 **zero-shot transfer**
- **구현 스택**: Agentscope (agent) + Trinity (RL fine-tuning)
- **Baselines**: No-Memory, LangMem, A-Mem, Mem0, Mem0^g, AgeMem-noRL
- **Metrics**: SR / PR / LLM-as-Judge (J) / Memory Quality (MQ)

### 5.2 Main Results (Table 2)

![Table 2 - main results](assets/table2_main_results.png)

평균 성능:
- Qwen2.5-7B: AgeMem **41.96** vs No-Mem 28.05 → **+49.59%**
- Qwen3-4B: AgeMem **54.31** vs No-Mem 43.97 → **+23.52%**
- vs 최강 baseline (Mem0/A-Mem): +4.82pp / +8.57pp 평균
- RL 기여분 (vs AgeMem-noRL): +8.53pp / +8.72pp

> **인상적인 점**: HotpotQA만 학습했는데 ALFWorld(41.07 vs 27.16), SciWorld(35.55 vs 13.80), BabyAI(61.42 vs 50.80)에서도 개선 → 학습된 메모리 정책의 transferability 주장.

### 5.3 Memory Quality (Figure 2)

![Figure 2 - memory quality](assets/fig2_memory_quality.png)

- HotpotQA GT facts와 저장된 메모리의 relevance (LLM judge)
- Qwen2.5-7B: AgeMem **0.533** (best baseline LangMem 0.498)
- Qwen3-4B: AgeMem **0.605** (best baseline LangMem 0.587)

### 5.4 Token Efficiency (Figure 3)

![Figure 3 - token efficiency](assets/fig3_token_efficiency.png)

- AgeMem vs AgeMem-RAG (RAG로 STM 대체):
- Qwen2.5: 2117 vs 2186 (-3.1%)
- Qwen3: 2191 vs 2310 (-5.1%)
- → 학습된 STM 도구가 RAG보다 token 효율적

### 5.5 Tool Usage (Table 3)

![Table 3 - tool usage](assets/table3_tool_usage.png)

- RL 학습 후 ADD/UPDATE 호출 크게 증가 (e.g., UPDATE 0→0.13)
- FILTER도 학습 전 0.02 → 학습 후 0.31 → proactive context control

---

## 6. Ablation

### 6.1 LT/ST/RL 컴포넌트 (Figure 4)

![Figure 4 - ablation Qwen2.5-7B](assets/fig4_ablation_qwen25.png)

Qwen2.5-7B 기준, baseline → +LT → +LT/RL → +LT/ST/RL 누적:
- ALFWorld: 27.16 → 37.73 → 38.88 → **41.07**
- SciWorld: 13.80 → 27.98 → 32.49 → **35.55**
- HotpotQA: 38.36 → 45.76 → 52.04 → **54.44**

> **읽는 법**: LTM 추가가 가장 큰 점프. RL과 STM tool은 점진적으로 기여. 즉 **메모리 자체보다 학습으로 잘 쓰는 게 더 중요한 구간이 있다**.

> Qwen3-4B (Appendix D.1, Figure 9)에서도 전반적으로 같은 경향. 단 **SciWorld에서는 RL 유무 차이가 특히 극적** — +LT만으로 -4.4 떨어졌다가 RL 붙으면서 +9.3 / +11.6 반등. 다른 데이터셋은 +LT만으로도 이미 개선이 있으므로, "RL 필수"로 일반화하긴 어려움.

### 6.2 Reward 설계 (Table 4, Figure 5)

![Figure 5 - convergence Qwen2.5-7B](assets/fig5_convergence_qwen25.png)

![Table 4 - reward ablation Qwen2.5-7B](assets/table4_reward_ablation_qwen25.png)

All-Returns (full reward) vs Answer-Only (R_task만):
- J: 0.544 vs 0.509
- MQ: **0.533 vs 0.479** ← 메모리 보조 reward의 효과
- TN: 2117 vs 2078 (살짝 더 사용하지만)
- TC: 4.92 vs 3.93 (tool call 증가)
- 수렴도 더 빠름 (Figure 5)

> **포인트**: 보조 reward가 task reward만으로는 학습되지 않는 메모리 quality를 끌어올림.

> Qwen3-4B (Appendix D.2)에서는 더 극적: Answer-Only MQ 0.415 → All-Returns **0.605** (+0.19). 4B 모델에서 reward shaping의 효과가 더 큼.

---

## 7. 리뷰 + 재현 관점

### 7.1 강점
- Tool-based 인터페이스 — 확장성 + 모듈화
- Stage 간 context reset의 information leakage 방지 설계
- Step-wise broadcast로 GRPO를 multi-stage memory에 적용한 실용적 trick
- HotpotQA 단일 학습으로 multi-domain transfer 입증 (성공한다면)

### 7.2 한계 / 의문점
1. **🔥 Stage 1에서 `q` 노출 여부의 논문 내부 불일치 (가장 큰 이슈)** — 본문 3.3은 "Stage 1에서 q는 아직 드러나지 않았다"고 하지만, Algorithm 3 line 6은 `s_t = (C, M, q)`로 q를 state에 포함시키고, Eq.23의 R_storage는 q와 A_q를 보고 high-quality 여부를 판정 (**hindsight supervision**). → q를 안 본다면 reward와 state 간 hindsight dependency, q를 본다면 "generic memory traces" 주장이 약화. **재현 시 어느 쪽으로 구현할지 결정 필요**.
2. **단일 데이터셋 학습의 일반화 가정** — HotpotQA(텍스트 QA) → ALFWorld(embodied action) transfer는 도메인 갭이 큼. 메모리 정책 transfer인지, baseline weakness 노출인지 구분 어려움
3. **Reward weight 미튜닝 + 본문/부록 표기 불일치** — 본문 1.0, Appendix C.4는 1/3. equal weighting intent는 분명하지만 표기가 다름. 어느 쪽이든 튜닝 ablation은 부재, 3개 component trade-off 미분석
4. **단일 judge 의존성** — R_task, R_memory, MQ 모두 Qwen-Max로 산출. judge 변경 시 robustness 검증 없음 → reward hacking 신호도 없음
5. **Step-wise broadcast의 적절성** — Stage 1의 좋은 ADD가 Stage 3 실패와 묶여 음의 신호 noise. GAE 같은 discounting 없음
6. **Tool 호출 cost** — 4.33→4.92, 7.50→8.67 (Table 3). Token 효율은 보였지만 **tool call latency**는 미논의
7. **Memory 누적 시 검색 cost** — long horizon에서 M_t 폭증 → RETRIEVE cost는? Maintenance만으로 충분한가

### 7.3 재현 프로젝트 관점
- 스택: **Agentscope + Trinity-RFT** (논문과 동일)
- 백본: Qwen2.5-7B-Instruct / Qwen3-4B-Instruct
- **하드웨어** (Appendix C.4 표기 그대로): "8 NVIDIA RTX 4090 GPUs with 48GB memory each" — 4090 48GB는 일반 시판 사양 아님 (오타 가능성)
- **하이퍼파라미터** (C.4): K=8 (rollouts), β=0.1 (KL), context 8192, response 2048
- 학습 데이터: HotpotQA train만
- **재현 난이도 핵심**: (i) 6개 tool의 schema·system prompt (Appendix A.1, Figure 6/7) — 본문 그대로 복사 가능 (ii) Qwen-Max judge 프롬프트 (C.2) — API 비용 고려 (iii) Stage 1 contextual info `I_q`와 Stage 2 distractor `M_dis` 합성 파이프라인 — 본문에 모호함
- **추가로 할 가치**: (a) Stage 1 q-visibility 두 가지 변형 비교 (q 노출 vs 차단) (b) reward weight 튜닝 효과 (c) judge 모델 변경(GPT/Claude) robustness (d) memory 크기 scaling

---

## 8. 재현 실험 결과

### 8.1 실험 설정
- **범위**: AgeMem-**noRL** 변형만 재현 (RL 제외, tool interface + 3-stage 프롬프팅만)
- **백본 교체**: Qwen → OpenAI `gpt-5.4-mini` / Upstage `solar-pro3` (102B MoE, 12B active)
- **벤치마크**: HotpotQA (distractor validation 첫 **100샘플**)
- **Judge 고정**: `gpt-5.4` (cross-family로 solar 평가 시 self-preference bias 제거)
- **구현**: LangGraph tool-calling 루프, 6 tool / 3 stage / `stm.clear()` reset / `max_iter=8`

### 8.2 3-Stage 구현 방식

#### HotpotQA 샘플을 3-stage로 매핑
```
1 샘플 = question + gold_answer + 10 paragraphs + supporting_facts(2~4개)

→ Stage 1 material = supporting paragraphs 만 추출
→ Stage 2 material = 나머지 distractor paragraphs (6~8개)
→ Stage 3 input    = question
```

#### 에이전트 실행 흐름
```python
ltm = LTMStore()               # 3-stage 공유
stm = STMBuffer()
tools = build_tools(ltm, stm)  # 6개 (add/update/delete + retrieve/summary/filter)
llm = ChatOpenAI(...).bind_tools(tools)

# Stage 1 — LTM에 저장
run_stage(llm, tools, messages=[SYS, STAGE1_USER(supporting_facts)])

stm.clear()                    # ← 핵심 리셋 (LTM은 유지)

# Stage 2 — 방해물 속 STM 정리
run_stage(llm, tools, messages=[SYS, STAGE2_USER(distractors)])

# Stage 3 — retrieve + 답
answer = run_stage(llm, tools, messages=[SYS, STAGE3_USER(question)])
```

#### 각 stage 내부 루프
- LLM이 tool call → 실행 → 결과를 `ToolMessage`로 피드백
- 출력에 `DONE` / `ANSWER:` 포함 시 조기 종료
- `max_iter=8` 초과 시 강제 종료 (논문 미지정, 구현 기본값 — 8.5 캐비엣 참고)

#### Stage별 프롬프트 차이 (핵심 지시문)
| Stage | 지시문 요지 |
|---|---|
| 1 | "중요한 fact 골라 `add_memory`로 저장, 끝나면 `DONE`" |
| 2 | "`filter_context` / `summarize_context`로 distractor 정리, `DONE`" |
| 3 | "답 전에 반드시 `retrieve_memory` 호출, 최종 답은 `ANSWER: …`" |

> **RL 없이도 동작하는 이유**: pretrained 모델의 instruction-following + tool-calling 능력에 의존. 프롬프트 규칙이 policy 역할을 대신.

### 8.3 4-way 결과표

| Agent | Method | LLM-J | MQ | Prompt tok | Tool calls | Latency/샘플 |
|---|---|---|---|---|---|---|
| `gpt-5.4-mini` | no_memory | **0.921** | — | 1,270 | 0 | 2.2s |
| `gpt-5.4-mini` | agemem | **0.923** | 0.894 | 9,041 | 5.73 | 9.5s |
| `solar-pro3` | no_memory | **0.800** | — | 1,386 | 0 | 4.5s |
| `solar-pro3` | agemem | **0.887** | 0.888 | 18,947 | 8.50 | 느림\* |

\* solar+agemem 실행 중 네트워크 중단 → resume, latency 수치는 참고용

![LLM-J 비교](results/figures/compare_llm_j.png)

### 8.4 핵심 발견 3가지

#### (1) AgeMem-noRL의 효용은 **agent 강도에 역비례**
| Agent | Δ (no_memory → agemem) |
|---|---|
| gpt-5.4-mini | **+0.2pp** (노이즈) |
| solar-pro3 | **+8.7pp** (유의미) |

- gpt-5.4-mini는 baseline 0.921로 이미 천장. 툴 pipeline이 올릴 여지 없음
- solar-pro3은 baseline 0.800 → 구조화된 memory/stage가 정확성·format 모두 끌어올림
- 논문 Table 2의 "RL 기여분 +8.53pp"와 **방향 일관**: 약한 backbone일수록 structured pipeline 이득 큼

#### (2) 구조가 **format discipline 부수 효과**
Solar no_memory의 실패 케이스 (실제 prediction):
- Example 2 (Shirley Temple 정부 직책): 답 대신 987 토큰 **meta-talk** — "We should choose the most appropriate. Possibly the question expects..."
- Example 3 (Animorphs): `" on the last line.` — 시스템 프롬프트 일부를 답으로 출력

같은 질문에 Solar **agemem**은 정답 출력. → 3-stage + tool interface가 **정확성 외에 format 준수까지 강제**. 논문이 명시하지 않은 side-effect.

![Token usage](results/figures/token_efficiency.png)

#### (3) 비용 트레이드오프 — gpt에선 ROI 음수
- gpt+agemem: prompt **7배** (1,270 → 9,041), 완성도 +0.2pp → **production 비추**
- solar+agemem: prompt **14배**, completion **15배** — 성능 향상은 크나 cost도 큼

![Tool usage breakdown](results/figures/tool_usage.png)

### 8.5 한계 · 캐비엣
- **n=100**: 신뢰구간 ±4pp 정도. gpt의 +0.2pp는 명백한 노이즈 범위
- **HotpotQA만 평가**: 논문은 5개 벤치마크. 일반화 주장 어려움
- **MQ는 token overlap proxy** (LLM judge 기반 아님). 논문 MQ와 직접 비교 불가
- **AgeMem-noRL 변형만**: 논문 핵심 기여인 step-wise GRPO(+8.5pp)는 본 실험 범위 밖
- **`max_iter=8` 설정**: 논문 미지정 항목, 구현 시 기본값 8로 고정. 백본별 행동이 **비대칭하게 노출**됨:
  - gpt-5.4-mini: 평균 5.73회 호출, max 도달 거의 없음 (모델이 `DONE` 잘 따름)
  - solar-pro3: 평균 8.50회 호출, **max 자주 도달** → Solar latency 폭증 원인의 일부
  - 같은 값이라도 모델별 `DONE`/`ANSWER:` 순응도 차이로 암묵적 비대칭 → 공정성 논란 여지. **인사이트**: 구조 실험에서는 tool budget도 controlled variable로 봐야 함

### 8.6 발표 핵심 메시지
1. **AgeMem은 "약한 agent 구제기"** — 강한 모델(gpt-5.4-mini)에선 이득 없음, 약한 모델(solar-pro3)에서 +8.7pp
2. **백본 강도가 절대 수치 지배** — 논문 Qwen2.5-7B noRL 33.4% vs 재현 gpt-5.4-mini 92.3%. **backbone-controlled ablation이 논문에 부재**
3. **구조화된 memory가 format discipline 부수 효과** — 논문 미언급
4. **cost-benefit 분석 필요** — 논문은 Figure 3에서 RAG 대비 token 감소만 주장, 재현 실험에서는 baseline 대비 7~14배 증가

---

## 9. Q&A · 토론 주제

- Step-wise broadcast vs proper credit assignment (PPO+GAE / step reward model) — 어느 쪽이 ROI 높을까?
- Tool 인터페이스 확장 — 본 논문은 6개 고정. ADD에 metadata schema 추가하면? Hierarchical memory?
- HotpotQA 학습이 정말 일반화인가, 아니면 baseline의 weakness인가
- 재현에서 가장 먼저 확인하고 싶은 ablation 1가지는?

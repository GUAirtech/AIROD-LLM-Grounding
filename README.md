# AIROD-LLM-Grounding

**Grounded LLM Building Simulator** — AIROD 프로젝트의 LLM 가상 시뮬레이터 (Grounding 최종 모델)

한국 기후의 상업용 건물 공조(HVAC)를 15분 단위로 예측하는 LLM 기반 가상 시뮬레이터입니다.
Qwen2.5-7B에 LoRA와 수치 입·출력 층을 더해 EnergyPlus 시뮬레이션 데이터로 학습(grounding)했습니다.
제어 입력(냉·난방 설정온도, 환기, 급기 풍량)과 외기·재실 조건이 주어지면 구역별 실내 온도·습도·CO₂와 냉난방 전기·가스 사용량의 다음 상태를 예측하므로,
강화학습 에이전트의 학습·평가 환경으로 쓸 수 있습니다.

*An LLM-based virtual simulator of commercial-building HVAC in Korean climates: Qwen2.5-7B + LoRA with numeric
input/output layers, grounded on EnergyPlus data. Given the control actions, weather and occupancy, it predicts the next
15-min zone temperature / humidity / CO₂ and HVAC electricity / gas, and serves as an environment for reinforcement
learning. Weights and code: CC BY-NC 4.0 (non-commercial research use only).*

이 저장소에는 **추론에 필요한 최소 코드, 학습된 가중치, 예제 입력**만 들어 있습니다. 학습 코드와 학습 데이터 생성 코드는 포함하지 않습니다.

## 모델

| 항목 | 내용 |
|---|---|
| 백본 | [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) (실행 시 Hugging Face Hub에서 내려받음, 학습에 쓴 revision 고정) |
| 학습 파라미터 | LoRA (r 16, α 32, q/k/v/o) 10.1M + 수치 입력 투영층·출력 헤드·구역 임베딩 32.3M |
| 입력 | 건물 설명(한국어 자연어) + 구역 목록, 직전 16스텝(4시간)의 외기·달력·구역 상태·냉난방 에너지·제어값 |
| 출력 | 다음 15분의 구역별 온도·상대습도·CO₂ 변화, 건물 냉난방 전기·가스(W/m²) 변화 |
| 학습 데이터 | EnergyPlus(Sinergym) 5구역 건물 변형 504동(공조 방식 7종) × 건물당 1년 에피소드 4개(기상 도시·운전 패턴이 다름) = 2,016 건물-연, 국내 5개 도시 TMYx 기상. 전체 844동(공조 방식 9종, 3,376 건물-연) 중 나머지는 검증·시험용 |
| 건물 설명 | Qwen2.5-14B-Instruct로 생성한 정성적 한국어 설명(수치 없음) |

예측은 자기회귀로 이어집니다. 하루(96스텝)를 시뮬레이션할 때 00:00의 상태만 실제 기록에서 가져오고, 이후 상태는 모델 예측을 다음 입력으로 다시 넣습니다.

## 설치

```bash
git clone https://github.com/GUAirtech/AIROD-LLM-Grounding.git && cd AIROD-LLM-Grounding
pip install -r requirements.txt
bash scripts/download_weights.sh          # Release에서 가중치(170 MB)를 내려받음
```

가중치 파일 SHA-256: `615b055a275df82a406620d5045ceac2f3d5c6d805f79f4fcef962fc87df40ce`

GPU 메모리는 배치 8에서 약 16 GiB(PyTorch 최대 할당량 기준), 배치 112에서 약 40 GB(nvidia-smi 기준)를 썼습니다. 첫 실행 때 Qwen2.5-7B(약 15 GB)를 내려받습니다.

## 사용법

```python
import numpy as np
from llm_sim.data import load_days
from llm_sim.env import LLMSimEnv

env = LLMSimEnv("llm_sim_v4_a100k.safetensors")       # device="cuda"
days = load_days()[:8]                                  # 예제 입력 (건물, 날짜별 외기·재실·직전 4시간 기록)
obs = env.reset(days)                                   # (8, 37) 관측
for h in range(96):
    u = np.zeros((len(days), 4), np.float32)            # 정책 출력 [-1, 1]^4 (설정온도·환기·풍량)
    obs, reward, done, info = env.step(u)
    # info["zone"] (8, 5, 3): 구역별 온도 °C·습도 %·CO2 ppm, info["bld"] (8, 2): 냉난방 전기·가스 W/m²
```

- `env.step(a, physical=True)` 로 물리 단위의 제어값(°C, 비율)을 직접 넣을 수도 있습니다.
- 건물에 없는 제어(예: 환기 장치가 없는 건물의 환기량)는 무시됩니다(`action_mask`).
- 관측·보상 정의는 [llm_sim/mdp.py](llm_sim/mdp.py) 에 있습니다.
  보상은 `-(정규화 에너지 + 재실 시 쾌적 범위 이탈/5 °C + 재실 시 CO₂ 1000 ppm 초과분/1000)` 입니다.

### 예제 실행

```bash
python examples/run_example.py --weights llm_sim_v4_a100k.safetensors --mode replay   # EnergyPlus 기록 제어 재생
python examples/run_example.py --weights llm_sim_v4_a100k.safetensors --mode habit    # 규칙 기반 정책
```

예제 336일 전체(배치 112, A100 80GB 1장, 각 약 5분)의 출력입니다.

| 모드 | 일 평균 보상 | 냉난방 에너지 (kWh/m²/일) | 쾌적 범위 이탈 (°C·h/일, 재실 시) |
|---|---|---|---|
| replay — LLM 시뮬레이터 | −15.354 | 0.301 | 5.994 |
| replay — EnergyPlus 기록 (정답) | — | 0.308 | 5.891 |
| habit — LLM 시뮬레이터 | −16.559 | 0.373 | 4.288 |

replay 모드에서 하루(96스텝) 자기회귀 예측의 구역 상태 RMSE는 온도 0.276 °C, 상대습도 1.045 %, CO₂ 10.751 ppm입니다.
이 값은 EnergyPlus 기록과 비교한 것입니다. **예제 14동의 에피소드는 모두 학습 데이터에 포함**되어 있으므로, 이 수치는 학습 데이터에서의 재현 정도이며 처음 보는 건물·기상에 대한 일반화 성능이 아닙니다.

## 예제 입력 형식

[examples/days.npz](examples/days.npz) 에는 14개 건물(공조 방식 7종 × 2동)의 2·5·8·11월 중 24일씩, 모두 336일이 들어 있습니다.
하루는 112행(직전 16스텝 + 96스텝)이고, 16번째 행(인덱스 15)이 그날 00:00입니다.

| 배열 | 형태 | 내용 |
|---|---|---|
| `exo` | (336, 112, 13) | 월, 일, 시, 분, 요일(월=0), 토요일, 일요일, 외기 온도, 외기 습도, 풍속, 풍향, 확산·직달 일사. 공휴일은 일요일로 표기 |
| `zone` | (336, 112, 5, 3) | 구역별 온도·습도·CO₂ (EnergyPlus 기록, 00:00 이후는 정답 비교용) |
| `bld` | (336, 112, 2) | 냉난방 전기·가스 W/m² |
| `act` | (336, 112, 4) | 기록된 제어값(난방·냉방 설정온도, 환기 비율, 급기 풍량 비율). 건물에 없는 제어는 NaN |
| `occ` | (336, 112, 5) | 구역별 재실 인원 |
| `habit_action` | (336, 96, 4) | 규칙 기반 "habit" 정책의 그날 제어값 |

건물 정보(구역 형상, 공조 방식, 제어 범위, 정격 용량, 한국어 설명 5종)는 [assets/buildings.json](assets/buildings.json) 에 있습니다.
같은 형식으로 다른 날짜·건물의 입력을 만들어 넣을 수 있습니다. 다만 학습 분포(5구역 단층 상업용 건물, 국내 기후)를 벗어나면 정확도는 보장되지 않습니다.

## 한계

- 학습·검증은 EnergyPlus 시뮬레이션 데이터로만 했습니다. 실제 건물 계측 데이터로 검증하지 않았습니다.
- 학습 건물은 하나의 5구역 형상에서 외피·내부 부하·공조 방식을 바꾼 변형들입니다.
- 하루 단위(96스텝) 자기회귀 예측을 기준으로 개발했습니다. 더 긴 구간에서는 오차가 누적될 수 있습니다.

## 라이선스

Copyright (c) 2026 GU Airtech Inc. (주식회사 지유에어테크)

- 코드, 가중치, 예제 데이터: [CC BY-NC 4.0](LICENSE) — 비상업적 연구 목적으로만 사용할 수 있습니다. 상업적 이용은 별도 문의.
- 백본 Qwen2.5-7B는 Apache-2.0이며 이 저장소에 포함되지 않습니다. 고지 사항은 [NOTICE](NOTICE) 를 보세요.

## 사사

<!-- TODO(공개 전): 협약서에 지정된 사사 문구로 교체. 아래는 초안이며 공식 문구 확인 전 -->
이 연구는 정보통신산업진흥원(NIPA) 2026년 고성능컴퓨팅 지원사업의 GPU 자원 지원을 받았습니다.

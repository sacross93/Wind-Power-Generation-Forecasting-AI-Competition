# 제3회 풍력발전량 예측 AI 경진대회 — BARAM 2026

> 기상예보 데이터 기반 풍력발전량 예측 AI 모델 개발 프로젝트

## 1. 무엇을 하는 프로젝트인가

**태백 가덕산/원동 풍력단지**의 3개 KPX 그룹에 대해, **2025년 1년치(8,760시간)의 시간별 발전량(kWh)** 을
기상 "예보" 데이터만으로 예측하여 제출하는 대회다.

| 예측 대상 | 구성 | 설비용량 | 라벨 제공 기간 |
|---|---|---:|---|
| `kpx_group_1` | VESTAS V126 × 6기 (1~6호기) | 21.6 MW (21,600 kWh/h) | 2022~2024 |
| `kpx_group_2` | VESTAS V126 × 6기 (7~12호기) | 21.6 MW (21,600 kWh/h) | 2022~2024 |
| `kpx_group_3` | UNISON U136 × 5기 | 21.0 MW (21,000 kWh/h) | **2023~2024** (2022년 없음) |

- 위치: 강원도 태백시 (약 37.28°N, 128.95°E), 허브높이 117 m 산악 능선 단지
- 학습 기간: 2022-01-01 01:00 ~ 2025-01-01 00:00 (3년)
- 예측 기간: 2025-01-01 01:00 ~ 2026-01-01 00:00 (1년)

## 2. 평가 방식 — 이 대회의 핵심

`총점 = 0.5 × (1-NMAE) + 0.5 × FICR`, **실제 발전량이 설비용량의 10% 이상인 시간대만 평가**한다.

1. **NMAE**: `평균(|예측-실제| / 그룹 설비용량)` — 그룹별 계산 후 3개 그룹 평균. 일반적인 회귀 정확도.
2. **FICR (정산금획득률)**: 시간별 오차율(nMAE)에 따라 계단식으로 정산금이 발생한다.
   - 오차율 ≤ 6% → 4원/kWh, 6~8% → 3원/kWh, 8% 초과 → **0원**
   - `FICR = 획득 정산금 / 이론상 최대 정산금(전부 4원일 때)`, 정산금은 **실제 발전량 가중**

**전략적 함의** (이 프로젝트의 모델링 방향을 결정한 요소):

- FICR은 계단 함수라서 "오차 6.1% → 5.9%"로 줄이는 것이 "15% → 10%"로 줄이는 것보다 훨씬 가치 있다.
  즉 평균 오차만 줄이는 학습(MAE/MSE)과 최적 방향이 완전히 일치하지 않는다.
- 정산금이 실제 발전량 가중이므로 **발전량이 큰 시간대의 정확도가 FICR에 더 중요**하다.
- 실제 발전량 < 설비용량 10%인 시간대는 아예 평가에서 빠진다 → 저출력 구간의 오차는 (평가상) 무의미하다.

## 3. 사용 가능한 데이터

| 파일 | 내용 | 비고 |
|---|---|---|
| `train/ldaps_train.csv`, `test/ldaps_test.csv` | 기상청 LDAPS 예보 (1.5km 해상도, 16격자) | 50m 바람, 경계층 등 |
| `train/gfs_train.csv`, `test/gfs_test.csv` | NOAA GFS 예보 (0.25° 해상도, 9격자) | **80m/100m 바람**, 850/700/500hPa 상층 |
| `train/train_labels.csv` | 그룹별 시간별 실제 발전량 (타깃) | 그룹3은 2023년부터 |
| `train/scada_*_train.csv` | 터빈별 10분 단위 실측 (power, 풍속, 풍향) | **학습 기간만 제공** → 직접 입력 불가, 분석/보조용 |
| `info.xlsx` | 터빈 메타 (위치, 허브높이, 그룹 매핑) | |

핵심 제약: 예보는 **전날 09시 KST 초기화 자료**(당일 13시부터 사용 가능)이므로 예측 시점 기준
리드타임 12~36시간의 day-ahead 예측 문제다. 미래의 SCADA/실측은 사용할 수 없다.

## 4. 저장소 구조 및 작업 히스토리

이 프로젝트는 "어떤 생각으로 무엇을 했는지"의 기록을 남기는 것을 목표로 한다.
**docs/ 를 01→05 순서로 읽으면 전체 스토리가 이어진다.**

```
practice2/
├── README.md                      ← (지금 이 문서) 대회/프로젝트 개요
├── docs/
│   ├── 01_eda_insights.md         ← 데이터 분석 과정과 인사이트 기록
│   ├── 02_baseline_model.md       ← 1차 베이스라인 모델링: 설계 근거와 결과
│   ├── 03_problem_analysis.md     ← 베이스라인의 문제점 진단 (오차 분해, 가설 검증)
│   ├── 04_final_model.md          ← 개선 모델링과 최적화 과정
│   ├── 05_final_report.md         ← 1차 제출 보고서 (요약, 성능, 회고)
│   ├── 06_round2_improvement.md   ← public 점수(0.6206) 진단과 2라운드 재설계
│   ├── 07_round3_4_breakthrough.md ← 신경망 앙상블 + 외부 공개 예보(ECMWF/ICON) 돌파구
│   ├── 08_round5_physics.md       ← 역학적 전처리: MCP/안정도 기각, 물리 2단계 멤버 채택
│   ├── 09_round6_data_hygiene.md  ← 라벨 클리닝(가동률) 채택, null importance 변수선택 기각
│   ├── 10_round7_ext_full.md      ← E24(2024전용 외부 풀강도) 10% 블렌드 채택
│   ├── 11_round8_provided_only.md ← 제공 데이터 한정 전환, 그룹별 격자바람(FA) 채택
│   ├── 12_lb_reality_check.md     ← ★LB가 로컬CV를 반박: 클리닝=과대예측, v4최고, 검증원칙 재정립
│   └── 13_code_audit_rule_compliance.md ← ★멀티에이전트 감사: lead 리키지(규정위반)/ws50max/foldA 수정
├── src/
│   ├── metric.py                  ← 대회 공식 평가 산식 구현
│   ├── features.py                ← 피처 엔지니어링 공통 모듈
│   ├── eda_01_overview.py         ← EDA: 데이터 품질/기간/결측
│   ├── eda_02_wind_power.py       ← EDA: 바람-발전량 관계 (파워커브)
│   ├── eda_03_forecast_quality.py ← EDA: 예보 품질 (예보 vs SCADA 실측)
│   ├── train_baseline.py          ← 베이스라인 학습/검증
│   ├── error_analysis.py          ← 베이스라인 오차 분석
│   ├── exp_improvements.py        ← 1라운드 개선 실험 E1~E6
│   ├── exp_followup.py            ← 1라운드 후속 E7~E8 (α 탐색/보정 기각)
│   ├── train_final.py             ← 1차 최종 모델 학습/검증
│   ├── make_submission.py         ← 1차 제출 파일 생성
│   ├── exp_round2*.py             ← 2라운드 실험 R1~R12 (이중 폴드)
│   └── make_submission2.py        ← 2차 제출 파일 생성 (submission_v2.csv)
├── output/
│   ├── figures/                   ← 분석 그림
│   ├── results/                   ← 실험 결과 (json/csv)
│   ├── submission.csv             ← 1차 제출 (private 0.62063)
│   └── submission_v2.csv          ← 2차 제출 (2라운드 최종)
└── train/, test/, info.xlsx       ← 대회 제공 데이터 (원본 그대로)
```

## 5. 재현 방법

```bash
# 환경: Python 3.14 (.venv), pandas/numpy/scikit-learn/lightgbm/matplotlib/openpyxl
uv pip install --python .venv/bin/python pandas numpy scikit-learn lightgbm matplotlib openpyxl

.venv/bin/python src/eda_01_overview.py       # EDA 1: 데이터 개요
.venv/bin/python src/eda_02_wind_power.py     # EDA 2: 파워커브
.venv/bin/python src/eda_03_forecast_quality.py  # EDA 3: 예보 품질
.venv/bin/python src/train_baseline.py        # 베이스라인 학습/검증
.venv/bin/python src/error_analysis.py        # 오차 분석
.venv/bin/python src/train_final.py           # 최종 모델 학습/검증
.venv/bin/python src/make_submission.py       # 제출 파일 생성
```

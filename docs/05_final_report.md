# 05. 최종 보고서 — BARAM 2026 풍력발전량 예측

> 제출물: `output/submission.csv` (2025년 8,760시간 × 3그룹)
> 전체 여정: [README](../README.md) → [01 EDA](01_eda_insights.md) → [02 베이스라인](02_baseline_model.md)
> → [03 문제 진단](03_problem_analysis.md) → [04 개선/최적화](04_final_model.md) → (본 문서)

## 1. 요약

태백 가덕산/원동 풍력단지 3개 KPX 그룹의 2025년 시간별 발전량을 LDAPS·GFS 기상예보만으로 예측했다.
2024년 홀드아웃 기준 최종 성능:

| | 베이스라인 | **최종 모델** | 개선 |
|---|---:|---:|---:|
| 총점 | 0.5887 | **0.6337** | +7.6% |
| 1-NMAE | 0.8620 | 0.8664 | +0.5% |
| FICR (정산금획득률) | 0.3154 | **0.4009** | **+27.1%** |

최종 레시피: **격자별·물리·이웃시간 피처 80개 + 그룹 통합 LightGBM + quantile α=0.8 + recency 가중
+ 5시드 앙상블 + 용량 클리핑** (상세: docs/04)

## 2. 무엇이 점수를 만들었나 (기여도 순)

1. **quantile α=0.8 학습 (+0.020)** — 이 대회 최대의 레버. MAE 학습은 고출력 구간을 최대 -31%
   과소예측(수축 편향)했고, FICR은 실제 발전량 가중이라 이 편향이 치명적이었다. 손실함수를
   상향 분위수로 바꿔 편향을 "내재적으로" 해소했다. α는 2023/2024 두 해에서 교차 검증해 확정.
2. **피처 형태 전환 (+0.013)** — 격자 평균 → 격자별 개별 풍속(LDAPS가 뭉개지던 문제 해소),
   물리 파생(ρ·v³ 등), 예보 이웃시간 통계(이벤트 타이밍 오차 흡수).
3. **5시드 앙상블 (+0.004)** — 예측 분산 축소가 FICR 6% 문턱 통과율을 직접 올림.
4. **통합 모델 + recency 가중 (+0.002)** — 그룹3(데이터 2년, UNISON) nMAE 개선. "데이터 양보다
   최신성"이라는 반사실 실험(H3) 결과를 반영.

**기각한 것**: 출력구간별/전역 사후 캘리브레이션 — 검증 점수는 올라 보였지만 반년 뒤 기간으로의
전이 검증에서 두 번 모두 실패(과보정). "quantile 위에 배율을 얹으면 이중 보정"이라는 교훈.

## 3. 데이터에서 얻은 핵심 발견 (자세히: docs/01)

- **VESTAS SCADA power의 16.8%가 오염된 이상치**(±5천만 kWh) — 유효범위 필터 후 라벨과 상관 0.9998.
  라벨 = 터빈 출력의 물리적 합임을 검증, `power_kw10m`의 단위(10분 에너지)도 규명.
- **단지 고도 ~1,000m → GFS 지상풍은 -2.9 m/s 과소예보, 850hPa 상층풍이 GFS 최강 변수**(상관 0.84).
  실제로 최종 모델 중요도 2위가 `gf_ws700`, 상층풍 계열이 다수 상위권.
- LDAPS(1.5km)가 주력 소스지만 **최근접 격자 ≠ 최적 격자** — 격자 선택을 모델에 맡기는 설계로 연결.
- 평가는 실측 ≥ 10% 용량 시간대(전체의 54~61%)만 대상, 겨울 편중 — 시간순 연 단위 홀드아웃 채택 근거.

## 4. 한계와 다음 단계

1. **자연 오차 하한**: 잔차 자기상관 0.818 — 전선 통과 타이밍 같은 NWP 자체의 이벤트 오차는
   회귀 모델로 못 고친다. 개선하려면 다중 초기시각 예보(현재는 09시 1회분만 제공)나 앙상블 NWP가 필요.
2. **그룹3 (FICR 0.31)**: UNISON cut-out 거동이 여전히 최대 약점. 터빈별 물리 파워커브 모델과의
   하이브리드가 다음 시도 후보.
3. **2025년 분포 변화 리스크**: recency 가중이 완화하지만, 신규 터빈 증설·장기 커테일먼트 등
   운영 변화는 예보 데이터로 감지 불가.
4. α는 그룹 공통 0.8 — 그룹별 α 최적화는 홀드아웃 1개 연도로는 과적합 위험이 있어 보류했다.

## 5. 재현 및 산출물 지도

```bash
uv pip install --python .venv/bin/python pandas numpy scikit-learn lightgbm matplotlib openpyxl
cd src
../.venv/bin/python eda_01_overview.py        # EDA: 품질/분포/계절성
../.venv/bin/python eda_02_wind_power.py      # EDA: SCADA 정합성/파워커브 (오염 발견 히스토리 포함)
../.venv/bin/python eda_03_forecast_quality.py# EDA: 예보 품질/격자/상층풍
../.venv/bin/python train_baseline.py         # 베이스라인 (0.5887)
../.venv/bin/python error_analysis.py         # 진단: H1~H5 가설 검증
../.venv/bin/python exp_improvements.py       # 개선 실험 E1~E6
../.venv/bin/python exp_followup.py           # 후속 실험 E7~E8 (α 탐색/보정 기각)
../.venv/bin/python train_final.py            # 최종 모델 검증 (0.6337) + 레시피 저장
../.venv/bin/python make_submission.py        # 제출 파일 생성
```

| 산출물 | 내용 |
|---|---|
| `output/submission.csv` | 최종 제출 파일 (형식 검증 완료) |
| `output/results/*.json` | 모든 실험의 수치 기록 |
| `output/results/final_recipe.json` | 최종 레시피 (파라미터/시드/후처리) |
| `output/figures/*.png` | EDA 그림 (파워커브, 계절성 등) |

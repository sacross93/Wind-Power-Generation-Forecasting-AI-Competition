"""외부 공개 예보 수집 (Open-Meteo Previous Runs API) — 4라운드.

규칙 준수 (docs/07에 상세 기록):
  - 공개 데이터: Open-Meteo previous-runs API, 무료/오픈 (CC-BY 4.0), 누구나 접근 가능
  - 데이터 리키지: 예측 기준시점 = 예측일 전날 14:00 KST.
    * ECMWF 00Z 런은 D-1 17:00 KST경 공개 -> D-1 발령 사용 불가
    * 따라서 모든 모델에서 previous_day2 (D-2 발령, 늦어도 D-2 저녁 공개)만 사용 -> 안전
  - 아카이브 커버리지: 2024-01 ~ (2022~23은 미제공 -> 학습 시 NaN, LightGBM 네이티브 처리)

수집: 태백 가덕산 (37.285, 128.96)
  - ecmwf_ifs025 : ws100, wd100, t2m
  - icon_seamless: ws120(허브 117m 근접!), ws180, wd120, gust10, t2m
저장: external/ecmwf.csv, external/icon.csv (KST, 종료시각 라벨과 동일 규약의 정시)
"""

import json
import time
import urllib.parse
import urllib.request

import pandas as pd

ROOT = "/Users/ascentai/Desktop/code/study/practice2"
LAT, LON = 37.285, 128.96
SUFFIX = "_previous_day2"

MODELS = {
    "ecmwf": ("ecmwf_ifs025", ["wind_speed_100m", "wind_direction_100m", "temperature_2m"]),
    "icon": ("icon_seamless", ["wind_speed_120m", "wind_speed_180m", "wind_direction_120m",
                               "wind_gusts_10m", "temperature_2m"]),
}


def fetch(model_id, hourly_vars, start, end):
    q = urllib.parse.urlencode({
        "latitude": LAT, "longitude": LON,
        "start_date": start, "end_date": end,
        "hourly": ",".join(v + SUFFIX for v in hourly_vars),
        "models": model_id, "timezone": "Asia/Seoul",
    })
    url = f"https://previous-runs-api.open-meteo.com/v1/forecast?{q}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            print(f"  재시도 {attempt+1}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"수집 실패: {start}~{end}")


chunks = pd.date_range("2024-01-01", "2026-01-02", freq="90D")
for name, (model_id, hvars) in MODELS.items():
    frames = []
    for i in range(len(chunks) - 1):
        s = chunks[i].strftime("%Y-%m-%d")
        e = min(chunks[i + 1] - pd.Timedelta(days=1), pd.Timestamp("2026-01-01")).strftime("%Y-%m-%d")
        d = fetch(model_id, hvars, s, e)
        h = d["hourly"]
        df = pd.DataFrame({v: h[v + SUFFIX] for v in hvars},
                          index=pd.to_datetime(h["time"]))
        frames.append(df)
        print(f"{name} {s}~{e}: {len(df)}행, 비null {df.notna().mean().mean():.2%}", flush=True)
        time.sleep(1.0)
    out = pd.concat(frames)
    out.index.name = "kst_dtm"
    out.to_csv(f"{ROOT}/external/{name}.csv")
    print(f"saved -> external/{name}.csv ({len(out)}행)", flush=True)

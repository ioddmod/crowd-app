"""
혼잡도 예측 웹앱의 계산 로직 모음 (Streamlit 화면 코드와 분리)

- 데이터/모델 불러오기
- 장소별 Q25·Q50·Q75 기준으로 혼잡도 분류
- Random Forest 모델로 '1시간 후' 혼잡도 예측
- 요일×시간 패턴으로 '먼 미래(방문 날짜·시간)' 혼잡도 추정
- 추천 방문 시간 계산
"""
from pathlib import Path
import datetime as dt
import warnings

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

def find_file(name, default_dir):
    """파일을 data/·models/·맨 위·하위 폴더 어디에 두든 찾아준다.
    (GitHub 업로드 때 폴더 구조가 바뀌거나, Mac에서 한글 파일명 형식이 달라지는 경우 대비)"""
    import unicodedata
    want = unicodedata.normalize("NFC", name)
    first = default_dir / name
    if first.exists():
        return first
    for p in BASE_DIR.rglob("*"):
        if p.is_file() and unicodedata.normalize("NFC", p.name) == want:
            return p
    return first  # 끝까지 없으면 원래 경로 (오류 메시지에 기대 위치가 보이도록)


DATA_FILE = find_file("processed_data.csv", DATA_DIR)
MODEL_FILE = find_file("congestion_model.pkl", MODEL_DIR)
PRED_FILE = find_file("actual_vs_pred.csv", DATA_DIR)
ACC_FILE = find_file("place_accuracy.csv", DATA_DIR)
XLSX_FILE = find_file("analysis.xlsx", DATA_DIR)

PLACES = ["홍대", "성수", "강남", "명동", "여의도"]
LABELS = ["여유", "보통", "약간 붐빔", "붐빔"]
COLORS = {"여유": "#2E9E5B", "보통": "#E8B931", "약간 붐빔": "#F07F2D", "붐빔": "#D64545"}
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
KST = dt.timezone(dt.timedelta(hours=9))  # 한국은 서머타임이 없어서 고정 +9시간으로 충분

# ---------------------------------------------------------------------------
# [자체 추가 자료] 공휴일 목록
#   출처: 「관공서의 공휴일에 관한 규정」, 우주항공청 2026년 월력요항
#   (데이터에서도 이 날짜들의 평일 인구가 평소의 37~60% 수준으로 떨어지는 것을 확인함)
#   용도: ① 요일×시간 패턴을 만들 때 공휴일은 빼고 계산
#         ② 미래 날짜가 공휴일이면 '일요일 패턴'으로 추정
# ---------------------------------------------------------------------------
HOLIDAYS = {
    "2026-08-15": "광복절",
    "2026-08-17": "광복절 대체공휴일",
    "2026-09-24": "추석 연휴",
    "2026-09-25": "추석",
    "2026-09-26": "추석 연휴",
    "2026-10-03": "개천절",
    "2026-10-05": "개천절 대체공휴일",
    "2026-10-09": "한글날",
    "2026-12-25": "성탄절",
    "2027-01-01": "신정",
}
MAX_FORECAST_DATE = dt.date(2027, 1, 31)  # 공휴일 목록이 확인된 범위까지만 날짜 선택 허용


def now_kst():
    return dt.datetime.now(KST).replace(tzinfo=None)


def is_holiday(d):
    return pd.Timestamp(d).strftime("%Y-%m-%d") in HOLIDAYS


def pattern_weekday(d):
    """패턴 추정에 사용할 요일. 공휴일이면 일요일 패턴을 사용."""
    return "일" if is_holiday(d) else WEEKDAYS[pd.Timestamp(d).dayofweek]


# ---------------------------------------------------------------------------
# 데이터 & 기준
# ---------------------------------------------------------------------------
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"데이터 파일이 없어요: 'processed_data.csv'를 저장소의 data 폴더에 올려주세요. "
            f"(지금 저장소에 있는 파일: {sorted(p.name for p in BASE_DIR.iterdir())})")
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = df["hour"].astype(int)
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    df["is_holiday"] = df["date"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS)
    return df


def compute_thresholds(df):
    """preprocess.py와 같은 방식: 장소별 인구의 Q25, Q50, Q75"""
    q = df.groupby("place")["population"].quantile([0.25, 0.50, 0.75]).unstack()
    q.columns = ["q25", "q50", "q75"]
    return q.reindex(PLACES)


def classify(place, population, thresholds):
    t = thresholds.loc[place]
    if population <= t["q25"]:
        return 0
    if population <= t["q50"]:
        return 1
    if population <= t["q75"]:
        return 2
    return 3


def build_pattern(df):
    """장소×요일×시간별 과거 인구 분포 (공휴일 제외).
    평균 대신 중앙값을 쓰는 이유: 여의도 9/5 저녁처럼 행사성 급증값에 덜 흔들리게 하려고."""
    base = df[~df["is_holiday"]]
    g = base.groupby(["place", "weekday", "hour"])
    pat = g["population"].agg(
        median="median",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
        mean="mean",
        n="count",
    )
    # 과거 같은 요일·시간에 각 혼잡도가 나온 비율
    shares = (
        base.groupby(["place", "weekday", "hour"])["congestion_level"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reindex(columns=[0, 1, 2, 3], fill_value=0)
    )
    shares.columns = [f"p_{lab}" for lab in LABELS]
    return pat.join(shares)


# ---------------------------------------------------------------------------
# 미래(방문 날짜) 추정 : 요일×시간 패턴
# ---------------------------------------------------------------------------
def estimate_day(place, date, pattern, thresholds):
    """해당 날짜 0~23시 혼잡도 추정표"""
    wd = pattern_weekday(date)
    rows = []
    for h in range(24):
        r = pattern.loc[(place, wd, h)]
        lvl = classify(place, r["median"], thresholds)
        rows.append({
            "place": place, "date": pd.Timestamp(date), "hour": h, "pattern_weekday": wd,
            "population": r["median"], "pop_q25": r["q25"], "pop_q75": r["q75"], "n": int(r["n"]),
            "level": lvl, "label": LABELS[lvl],
            **{f"p_{lab}": r[f"p_{lab}"] for lab in LABELS},
        })
    return pd.DataFrame(rows)


def recommend_hours(day_df, start_hour, end_hour, desired_hour, k=3):
    """활동 시간대 안에서 가장 여유로운 시간 k개 + 원하는 시간 ±2시간 내 최선"""
    cand = day_df[(day_df["hour"] >= start_hour) & (day_df["hour"] <= end_hour)]
    best = cand.sort_values(["level", "population"]).head(k)
    near = cand[(cand["hour"] - desired_hour).abs() <= 2].sort_values(["level", "population"]).head(1)
    return best, near


# ---------------------------------------------------------------------------
# 1시간 후 예측 : Random Forest (3번 담당 모델)
# ---------------------------------------------------------------------------
def load_model(df):
    """pkl 모델을 불러온다. 버전 문제 등으로 실패하면 같은 설정으로 다시 학습한다."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            bundle = joblib.load(MODEL_FILE)
            version_warn = [str(w.message) for w in caught if "version" in str(w.message)]
            note = "제공된 pkl 모델 사용" + (" (scikit-learn 버전이 달라 경고 발생)" if version_warn else "")
            # 한 건씩 예측할 때는 병렬 처리보다 단일 코어가 훨씬 빠름 (예측 결과는 동일)
            bundle["model"].set_params(classifier__n_jobs=1)
            return bundle, note
        except Exception as e:  # noqa: BLE001
            bundle = retrain_model(df)
            return bundle, f"pkl 불러오기 실패({type(e).__name__}) → 같은 설정으로 재학습한 모델 사용"


def make_features(data):
    """3번 담당 학습코드의 make_features와 동일한 로직 (재학습 대비용)"""
    df = data.copy().sort_values(["place", "date", "hour"]).reset_index(drop=True)
    g = df.groupby("place", sort=False)
    df["target_level"] = g["congestion_level"].shift(-1)
    df["target_date"] = g["date"].shift(-1)
    df["target_hour"] = g["hour"].shift(-1)
    for lag in [0, 1, 24, 168]:
        df[f"population_lag_{lag}"] = g["population"].shift(lag)
    df["current_level"] = df["congestion_level"]
    df["roll_mean_3"] = g["population"].transform(lambda s: s.rolling(3).mean())
    df["roll_mean_24"] = g["population"].transform(lambda s: s.rolling(24).mean())
    df["target_weekday"] = df["target_date"].dt.dayofweek.astype("Int64").astype(str)
    df["target_month"] = df["target_date"].dt.month.astype("Int64").astype(str)
    df["target_hour_cat"] = df["target_hour"].astype("Int64").astype(str)
    return df


def retrain_model(df):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    cat = ["place", "target_weekday", "target_month", "target_hour_cat"]
    num = ["population_lag_0", "population_lag_1", "population_lag_24", "population_lag_168",
           "current_level", "roll_mean_3", "roll_mean_24"]
    data = make_features(df).dropna(subset=cat + num + ["target_level", "target_date"])
    data["target_level"] = data["target_level"].astype(int)
    dates = sorted(data["target_date"].unique())
    train = data[data["target_date"] < dates[int(len(dates) * 0.8)]]
    model = Pipeline([
        ("preprocessing", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cat),
            ("numeric", "passthrough", num)])),
        ("classifier", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                              class_weight="balanced", random_state=42, n_jobs=-1)),
    ])
    model.fit(train[cat + num], train["target_level"])
    return {"model": model, "features": cat + num, "labels": LABELS}


def feature_row(place, base_ts, pop_at, thresholds):
    """기준 시각(base_ts)의 정보로 base_ts+1시간을 예측하기 위한 입력 1행.
    pop_at(ts): 해당 시각의 인구를 돌려주는 함수"""
    target = base_ts + pd.Timedelta(hours=1)
    p = lambda h: pop_at(base_ts - pd.Timedelta(hours=h))  # noqa: E731
    p0 = p(0)
    return pd.DataFrame([{
        "place": place,
        "target_weekday": str(target.dayofweek),
        "target_month": str(target.month),
        "target_hour_cat": str(target.hour),
        "population_lag_0": p0,
        "population_lag_1": p(1),
        "population_lag_24": p(24),
        "population_lag_168": p(168),
        "current_level": classify(place, p0, thresholds),
        "roll_mean_3": np.mean([p(i) for i in range(3)]),
        "roll_mean_24": np.mean([p(i) for i in range(24)]),
    }])


def predict_next_hour(bundle, place, base_ts, pop_at, thresholds):
    X = feature_row(place, base_ts, pop_at, thresholds)[bundle["features"]]
    model = bundle["model"]
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    probs = {LABELS[c]: float(proba[classes.index(c)]) if c in classes else 0.0 for c in range(4)}
    level = int(model.predict(X)[0])
    return level, probs, X.iloc[0]


def predict_next_hour_batch(bundle, place, base_list, pop_at, thresholds):
    """여러 기준 시각을 한 번에 예측 (그래프용)"""
    X = pd.concat([feature_row(place, ts, pop_at, thresholds) for ts in base_list],
                  ignore_index=True)[bundle["features"]]
    return bundle["model"].predict(X).astype(int)


def history_lookup(df):
    """실제 관측 데이터에서 인구를 찾는 함수 생성"""
    s = df.set_index(["place", "timestamp"])["population"]

    def make(place):
        sp = s.loc[place]
        return lambda ts: float(sp.loc[ts])
    return make


def pattern_lookup(pattern):
    """요일×시간 패턴(중앙값)으로 인구를 대신 채우는 함수 생성 (현재 시각 기준 예측용)"""
    def make(place):
        return lambda ts: float(pattern.loc[(place, pattern_weekday(ts), ts.hour), "median"])
    return make


# ---------------------------------------------------------------------------
# 모델 성능 (3번 담당 결과 파일 기반)
# ---------------------------------------------------------------------------
def load_eval(df):
    pred = pd.read_csv(PRED_FILE, encoding="utf-8-sig")
    pred["target_date"] = pd.to_datetime(pred["target_date"])
    pred["target_hour"] = pred["target_hour"].astype(int)  # 원본은 0.0 같은 실수형
    pred["timestamp"] = pred["target_date"] + pd.to_timedelta(pred["target_hour"], unit="h")
    # [자체 추가 분석] 단순 기준선: '1시간 후 = 지금 혼잡도'
    cur = df[["place", "timestamp", "congestion_level"]].copy()
    cur["timestamp"] = cur["timestamp"] + pd.Timedelta(hours=1)
    pred = pred.merge(cur.rename(columns={"congestion_level": "baseline_level"}),
                      on=["place", "timestamp"], how="left")
    acc = pd.read_csv(ACC_FILE, encoding="utf-8-sig")
    return pred, acc


def read_xlsx_sheet(name, header_row=2):
    """분석 엑셀의 시트를 표로 읽기 (제목 2줄 건너뜀)"""
    try:
        t = pd.read_excel(XLSX_FILE, sheet_name=name, header=header_row)
        return t.dropna(how="all").dropna(axis=1, how="all")
    except Exception:  # noqa: BLE001
        return None

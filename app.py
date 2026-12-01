"""
지금 어디가 붐빌까? — 서울 핫플 혼잡도 웹앱 (Streamlit)

실행:  streamlit run app.py
화면:  홈(장소 선택 / 한눈에 비교)  →  장소 상세(지도, 지금·1시간 후, 방문 날짜·시간 예측, 추천 시간)
"""
import os

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

import model_utils as mu
from model_utils import COLORS, LABELS, PLACES, WEEKDAYS

st.set_page_config(page_title="지금 어디가 붐빌까?", page_icon="🚶", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# 장소 정보 (지도 좌표는 각 장소 중심 부근의 대략적인 위치)
# ---------------------------------------------------------------------------
PLACE_INFO = {
    "홍대": {"emoji": "🎸", "desc": "버스킹과 젊음의 거리", "lat": 37.5563, "lon": 126.9236},
    "성수": {"emoji": "☕", "desc": "카페·팝업스토어 성지", "lat": 37.5446, "lon": 127.0557},
    "강남": {"emoji": "🏙️", "desc": "서울 대표 번화가", "lat": 37.4979, "lon": 127.0276},
    "명동": {"emoji": "🛍️", "desc": "쇼핑·관광 1번지", "lat": 37.5636, "lon": 126.9837},
    "여의도": {"emoji": "🌳", "desc": "한강공원과 빌딩숲", "lat": 37.5219, "lon": 126.9245},
}
FACE = {"여유": "😊", "보통": "🙂", "약간 붐빔": "😐", "붐빔": "😵"}
MESSAGE = {
    "여유": "사람이 적어서 여유롭게 둘러볼 수 있어요.",
    "보통": "적당히 사람이 있지만 다니기엔 불편하지 않아요.",
    "약간 붐빔": "사람이 꽤 많아요. 인기 있는 가게는 기다릴 수 있어요.",
    "붐빔": "매우 붐벼요. 가능하면 다른 시간을 추천해요.",
}
ACTIVE_START, ACTIVE_END = 9, 22   # 추천은 오전 9시 ~ 오후 10시 사이에서만

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1200px;}
.hero h1 {font-size: 2.3rem; margin-bottom: 0;}
.hero p {color: #666; margin-top: .2rem;}
.badge {color: #fff; padding: .18em .7em; border-radius: 1em; font-weight: 700; white-space: nowrap;}
.result {border-radius: 18px; padding: 1.3rem 1.5rem; color: #fff;}
.result .when {font-size: 1rem; opacity: .9;}
.result .lvl {font-size: 2.1rem; font-weight: 800; margin: .2rem 0;}
.result .msg {font-size: 1.05rem;}
.mini {border: 1px solid #e6e6e6; border-radius: 14px; padding: .9rem 1rem; height: 100%;}
.mini .t {color: #777; font-size: .9rem;}
.mini .v {font-size: 1.5rem; font-weight: 800; margin: .15rem 0;}
.mini .s {color: #888; font-size: .85rem;}
.cmp {width: 100%; border-collapse: collapse; font-size: 1rem;}
.cmp th {text-align: left; color: #777; font-weight: 600; border-bottom: 2px solid #eee; padding: .55rem .4rem;}
.cmp td {border-bottom: 1px solid #f0f0f0; padding: .6rem .4rem;}
.legend span {margin-right: .4rem;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 데이터·모델 (캐시)
# ---------------------------------------------------------------------------
@st.cache_data
def get_data():
    df = mu.load_data()
    return df, mu.compute_thresholds(df), mu.build_pattern(df)


@st.cache_resource(show_spinner="준비하는 중...")
def get_model(_df):
    return mu.load_model(_df)[0]


@st.cache_data(ttl=300, show_spinner="실시간 정보를 불러오는 중...")
def fetch_realtime(api_key):
    from realtime_api import get_realtime_data
    return get_realtime_data(api_key)


@st.cache_data
def day_estimate(place, date):
    _, th, pat = get_data()
    return mu.estimate_day(place, date, pat, th)


df, TH, PAT = get_data()
BUNDLE = get_model(df)
PATL = mu.pattern_lookup(PAT)

ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("place", None)
ss.setdefault("map_key", 0)
ss.setdefault("api_key", "")


def saved_key():
    try:
        key = st.secrets.get("SEOUL_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("SEOUL_API_KEY", "")


API_KEY = saved_key() or ss.api_key
REALTIME = None
if API_KEY:
    try:
        REALTIME = fetch_realtime(API_KEY).set_index("place")
    except Exception:
        REALTIME = None

NOW = mu.now_kst()
NOW_HOUR = pd.Timestamp(NOW).floor("h")
TODAY = NOW.date()


# ---------------------------------------------------------------------------
# 작은 도우미들
# ---------------------------------------------------------------------------
def hour_text(h):
    h = int(h)
    if h == 0:
        return "자정"
    if h == 12:
        return "정오"
    return f"오전 {h}시" if h < 12 else f"오후 {h - 12}시"


def date_text(d):
    d = pd.Timestamp(d)
    return f"{d.month}월 {d.day}일({WEEKDAYS[d.dayofweek]})"


def badge(label, size="0.95rem"):
    return f"<span class='badge' style='background:{COLORS.get(label, '#999')};font-size:{size}'>{label}</span>"


def rgb(hex_color, alpha=200):
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def ieyo(word):
    """받침 있으면 '이에요', 없으면 '예요'"""
    last = word[-1]
    return "이에요" if "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 else "예요"


def man(n):
    return f"{n / 10000:.1f}만"


def now_status(place):
    """지금 혼잡도: 실시간 값이 있으면 실시간, 없으면 예상값"""
    if REALTIME is not None and place in REALTIME.index:
        r = REALTIME.loc[place]
        if r["congestion"] in LABELS:
            sub = (f"약 {man(r['population_min'])}~{man(r['population_max'])}명"
                   if pd.notna(r["population_min"]) else "")
            t = str(r["updated_at"])[-5:] if pd.notna(r["updated_at"]) else ""
            return {"label": r["congestion"], "live": True, "sub": sub, "time": f"{t} 기준" if t else ""}
    lvl = day_estimate(place, TODAY).iloc[NOW.hour]["label"]
    return {"label": lvl, "live": False, "sub": "", "time": "예상"}


@st.cache_data(ttl=600)
def next_hour_label(place, base_ts):
    return LABELS[mu.predict_next_hour(BUNDLE, place, base_ts, PATL(place), TH)[0]]


def go_detail(place):
    ss.page, ss.place = "detail", place


def go_home():
    ss.page = "home"
    ss.map_key += 1   # 지도 선택 상태 초기화


def legend():
    st.markdown("<div class='legend'>" + "".join(badge(l, "0.8rem") + " " for l in LABELS) + "</div>",
                unsafe_allow_html=True)


def place_map(places, height, zoom, center, key, radius, alpha=170):
    rows = []
    for p in places:
        s = now_status(p)
        info = PLACE_INFO[p]
        rows.append({"place": p, "name": f"{info['emoji']} {p}", "lat": info["lat"], "lon": info["lon"],
                     "label": s["label"], "color": rgb(COLORS[s["label"]], alpha)})
    data = pd.DataFrame(rows)
    layers = [
        pdk.Layer("ScatterplotLayer", data, id="places", get_position=["lon", "lat"], get_fill_color="color",
                  get_radius=radius, radius_min_pixels=14, pickable=True, stroked=True,
                  get_line_color=[255, 255, 255], line_width_min_pixels=2),
        pdk.Layer("TextLayer", data, get_position=["lon", "lat"], get_text="place", get_size=15,
                  get_color=[30, 30, 30], get_pixel_offset=[0, -28],
                  # 한글 표시용: 문자열을 그대로 넘기려면 pdk.types.String 사용 (그냥 쓰면 수식으로 바뀜)
                  character_set=pdk.types.String("auto"),
                  font_family=pdk.types.String("Malgun Gothic, Apple SD Gothic Neo, Noto Sans CJK KR, sans-serif"),
                  font_weight=700),
    ]
    deck = pdk.Deck(layers=layers, map_style=None,
                    initial_view_state=pdk.ViewState(latitude=center[0], longitude=center[1], zoom=zoom),
                    tooltip={"html": "<b>{name}</b><br/>지금: {label}"})
    return st.pydeck_chart(deck, height=height, on_select="rerun", selection_mode="single-object", key=key)


# ===========================================================================
# 홈 화면
# ===========================================================================
def home():
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.markdown("<div class='hero'><h1>🚶 지금 어디가 붐빌까?</h1>"
                    f"<p>가고 싶은 곳을 골라보세요 · {date_text(TODAY)} {hour_text(NOW.hour)} {NOW.minute:02d}분</p></div>",
                    unsafe_allow_html=True)
    with top_r:
        st.write("")
        if st.button("🔄 새로고침", width="stretch"):
            fetch_realtime.clear()
            st.rerun()

    tab_pick, tab_cmp = st.tabs(["📍 장소 선택", "📊 한눈에 비교"])

    # ---------------- 장소 선택 ----------------
    with tab_pick:
        col_map, col_list = st.columns([3, 2], gap="large")
        with col_map:
            event = place_map(PLACES, 520, 11.3, (37.532, 126.99), f"home_map_{ss.map_key}", 450)
            objs = (event.selection or {}).get("objects", {}).get("places", []) if event else []
            if objs:
                go_detail(objs[0]["place"])
                st.rerun()
            legend()
            st.caption("지도의 동그라미를 눌러도 들어갈 수 있어요.")
        with col_list:
            for p in PLACES:
                info, s = PLACE_INFO[p], now_status(p)
                with st.container(border=True):
                    a, b, c = st.columns([2.6, 1.7, 1.3], vertical_alignment="center")
                    a.markdown(f"<div style='font-size:1.25rem;font-weight:700'>{info['emoji']} {p}</div>"
                               f"<span style='color:#888;font-size:.88rem'>{info['desc']}</span>",
                               unsafe_allow_html=True)
                    b.markdown(f"<div style='text-align:center'>{badge(s['label'])}"
                               f"<br><span style='color:#999;font-size:.75rem'>{s['sub'] or s['time']}</span></div>",
                               unsafe_allow_html=True)
                    c.button("보기 →", key=f"go_{p}", on_click=go_detail, args=(p,), width="stretch",
                             type="primary")

    # ---------------- 한눈에 비교 ----------------
    with tab_cmp:
        nows = {p: now_status(p) for p in PLACES}
        nxt = {p: next_hour_label(p, NOW_HOUR) for p in PLACES}
        order = sorted(PLACES, key=lambda p: (LABELS.index(nows[p]["label"]), LABELS.index(nxt[p])))
        best = order[0]
        st.success(f"지금 가장 여유로운 곳은 **{PLACE_INFO[best]['emoji']} {best}**{ieyo(best)} "
                   f"({nows[best]['label']} → 1시간 후 {nxt[best]})", icon="👍")

        cmp_date = st.date_input("비교할 날짜", value=TODAY, min_value=TODAY, max_value=mu.MAX_FORECAST_DATE,
                                 key="cmp_date")
        start = max(ACTIVE_START, NOW.hour + 1) if cmp_date == TODAY else ACTIVE_START

        rows = ""
        for p in order:
            est = day_estimate(p, cmp_date)
            cand = est[(est["hour"] >= start) & (est["hour"] <= ACTIVE_END)]
            if len(cand):
                good = cand.sort_values(["level", "population"]).iloc[0]
                bad = cand.sort_values(["level", "population"]).iloc[-1]
                good_txt = f"{hour_text(good['hour'])} {badge(good['label'], '0.75rem')}"
                bad_txt = f"{hour_text(bad['hour'])} {badge(bad['label'], '0.75rem')}"
            else:
                good_txt = bad_txt = "<span style='color:#aaa'>오늘은 지났어요</span>"
            rows += (f"<tr><td><b>{PLACE_INFO[p]['emoji']} {p}</b></td><td>{badge(nows[p]['label'])}</td>"
                     f"<td>{badge(nxt[p])}</td><td>{good_txt}</td><td>{bad_txt}</td></tr>")
        st.markdown(f"<table class='cmp'><tr><th>장소</th><th>지금</th><th>1시간 후</th>"
                    f"<th>{date_text(cmp_date)} 추천 시간</th><th>피하면 좋은 시간</th></tr>{rows}</table>",
                    unsafe_allow_html=True)

        st.markdown(f"#### {date_text(cmp_date)} 시간대별 혼잡도")
        hours = list(range(6, 24))
        z, txt = [], []
        for p in PLACES:
            est = day_estimate(p, cmp_date).set_index("hour").loc[hours]
            z.append(est["level"].tolist())
            txt.append([FACE[l] for l in est["label"]])
        scale = [[0, COLORS["여유"]], [.25, COLORS["여유"]], [.25, COLORS["보통"]], [.5, COLORS["보통"]],
                 [.5, COLORS["약간 붐빔"]], [.75, COLORS["약간 붐빔"]], [.75, COLORS["붐빔"]], [1, COLORS["붐빔"]]]
        lab = [[LABELS[v] for v in row] for row in z]
        fig = go.Figure(go.Heatmap(
            z=z, x=[hour_text(h) for h in hours], y=[f"{PLACE_INFO[p]['emoji']} {p}" for p in PLACES],
            colorscale=scale, zmin=-.5, zmax=3.5, showscale=False, text=txt, texttemplate="%{text}",
            customdata=lab, hovertemplate="%{y} · %{x}<br>%{customdata}<extra></extra>", xgap=3, ygap=3))
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed"),
                          plot_bgcolor="white")
        st.plotly_chart(fig, config={"displayModeBar": False})
        legend()

        st.markdown("#### 지도로 보기 (지금)")
        event = place_map(PLACES, 380, 11.1, (37.532, 126.99), f"cmp_map_{ss.map_key}", 450)
        objs = (event.selection or {}).get("objects", {}).get("places", []) if event else []
        if objs:
            go_detail(objs[0]["place"])
            st.rerun()


# ===========================================================================
# 장소 상세 화면
# ===========================================================================
def detail(place):
    info = PLACE_INFO[place]
    st.button("← 장소 목록으로", on_click=go_home)
    st.markdown(f"<div class='hero'><h1>{info['emoji']} {place}</h1><p>{info['desc']}</p></div>",
                unsafe_allow_html=True)

    col_map, col_now = st.columns([3, 2], gap="large")
    with col_map:
        place_map([place], 360, 14.8, (info["lat"], info["lon"]), f"detail_map_{place}", 220, alpha=110)
    with col_now:
        s = now_status(place)
        nxt_h = NOW_HOUR + pd.Timedelta(hours=1)
        nl = next_hour_label(place, NOW_HOUR)
        st.markdown(
            f"<div class='result' style='background:{COLORS[s['label']]}'>"
            f"<div class='when'>지금 {'· ' + s['time'] if s['time'] else ''}</div>"
            f"<div class='lvl'>{FACE[s['label']]} {s['label']}</div>"
            f"<div class='msg'>{MESSAGE[s['label']]}</div>"
            + (f"<div class='when' style='margin-top:.4rem'>{s['sub']}</div>" if s["sub"] else "")
            + "</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown(f"<div class='mini'><div class='t'>1시간 후 · {hour_text(nxt_h.hour)}</div>"
                    f"<div class='v'>{FACE[nl]} {badge(nl, '1.1rem')}</div>"
                    f"<div class='s'>{MESSAGE[nl]}</div></div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🗓️ 언제 방문할 예정이에요?")
    c1, c2 = st.columns([1, 2], gap="large")
    visit_date = c1.date_input("날짜", value=TODAY, min_value=TODAY, max_value=mu.MAX_FORECAST_DATE,
                               key=f"date_{place}")
    default_h = (NOW.hour + 1) % 24
    if not 8 <= default_h <= 22:
        default_h = 12
    visit_hour = c2.select_slider("시간", options=list(range(24)), value=default_h, format_func=hour_text,
                                  key=f"hour_{place}")

    est = day_estimate(place, visit_date)
    row = est.iloc[visit_hour]
    hol = mu.HOLIDAYS.get(pd.Timestamp(visit_date).strftime("%Y-%m-%d"))
    when = f"{date_text(visit_date)} {hour_text(visit_hour)}" + (f" · 🎌 {hol}" if hol else "")
    past = visit_date == TODAY and visit_hour <= NOW.hour

    r1, r2 = st.columns([3, 2], gap="large")
    with r1:
        st.markdown(
            f"<div class='result' style='background:{COLORS[row['label']]}'>"
            f"<div class='when'>{when} 예상</div>"
            f"<div class='lvl'>{FACE[row['label']]} {row['label']}</div>"
            f"<div class='msg'>{MESSAGE[row['label']]}</div></div>", unsafe_allow_html=True)
        if past:
            st.caption("이미 지난 시간이에요. 오늘 남은 시간이나 다른 날을 골라보세요.")

    start = max(ACTIVE_START, NOW.hour + 1) if visit_date == TODAY else ACTIVE_START
    best, near = mu.recommend_hours(est, start, ACTIVE_END, visit_hour)
    with r2:
        st.markdown("**⭐ 이 날 더 여유로운 시간**")
        if len(best):
            for _, b in best.iterrows():
                st.markdown(f"{hour_text(b['hour'])} &nbsp; {badge(b['label'], '0.85rem')}",
                            unsafe_allow_html=True)
        else:
            st.caption("오늘은 추천할 시간이 지났어요. 내일을 골라보세요.")
        if len(near) and int(near.iloc[0]["hour"]) != visit_hour and near.iloc[0]["level"] < row["level"]:
            n0 = near.iloc[0]
            st.info(f"조금만 바꿔보세요: **{hour_text(n0['hour'])}**에 가면 덜 붐벼요 ({n0['label']})", icon="💡")

    # 하루 흐름 그래프
    st.markdown(f"#### {date_text(visit_date)} 하루 혼잡 흐름")
    colors = [COLORS[l] for l in est["label"]]
    line = ["#111" if h == visit_hour else "rgba(0,0,0,0)" for h in est["hour"]]
    fig = go.Figure(go.Bar(
        x=[hour_text(h) for h in est["hour"]], y=est["population"], marker_color=colors,
        marker_line_color=line, marker_line_width=3, customdata=est["label"],
        hovertemplate="%{x}<br>%{customdata}<extra></extra>"))
    if len(best):
        fig.add_trace(go.Scatter(x=[hour_text(h) for h in best["hour"]], y=best["population"] * 1.07,
                                 mode="text", text=["⭐"] * len(best), textfont_size=18, hoverinfo="skip"))
    fig.add_annotation(x=hour_text(visit_hour), y=row["population"], text="선택한 시간", showarrow=True,
                       arrowhead=2, ay=-40, font=dict(size=12))
    fig.update_layout(height=330, showlegend=False, margin=dict(l=0, r=0, t=20, b=0), plot_bgcolor="white",
                      yaxis=dict(visible=False), xaxis=dict(tickangle=-45, tickfont=dict(size=10)))
    st.plotly_chart(fig, config={"displayModeBar": False})
    legend()
    st.write("")

    # 다른 장소 같은 시간
    st.markdown(f"#### 같은 시간, 다른 곳은?  <span style='color:#888;font-size:.9rem'>({when})</span>",
                unsafe_allow_html=True)
    others = [p for p in PLACES if p != place]
    cols = st.columns(len(others))
    for col, p in zip(cols, others):
        lbl = day_estimate(p, visit_date).iloc[visit_hour]["label"]
        with col, st.container(border=True):
            st.markdown(f"**{PLACE_INFO[p]['emoji']} {p}**<br>{badge(lbl, '0.85rem')}", unsafe_allow_html=True)
            st.button("보기", key=f"sw_{p}", on_click=go_detail, args=(p,), width="stretch")


# ===========================================================================
if ss.page == "detail" and ss.place in PLACES:
    detail(ss.place)
else:
    home()

if not saved_key():   # 키가 저장돼 있지 않을 때만 설정 메뉴 표시
    st.write("")
    with st.popover("⚙️ 실시간 정보 설정"):
        k = st.text_input("서울시 API 인증키", type="password", value="")
        if st.button("저장") and k:
            ss.api_key = k.strip()
            st.rerun()

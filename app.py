"""
META 시연 앱 — 닉네임을 넣으면 비슷한 레테와 비교해 부족한 부위를 보여 준다.

  python -m streamlit run app.py

같은 폴더에 있어야 하는 것: config.py(본인 API 키, config_example.py 참고), collect.py, preprocess.py,
main_groups.json, app_ref.npz, 최종 마스킹 오토인코더 파일(step4b_..._model.pt).
API 응답은 바꾸지 않고, collect.py · preprocess.py의 함수를 그대로 써서 학습 때와 같은 방식으로 특징을 만든다.
app_ref.npz에는 닉네임 없이 8,873명의 전투력과 스펙 요약만 들어 있다 (make_app_ref.py로 만듦).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import altair as alt
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import collect          # noqa: E402  (API 호출, 보스 프리셋 고르기)
import preprocess       # noqa: E402  (원본 -> 칸별 특징, 학습 때와 같은 규칙)
import ui               # noqa: E402
import model_adapter as M  # noqa: E402  (최종 모델 불러오기, 칸별 기대값·부족 점수)

st.set_page_config(page_title="META · 스펙 진단", page_icon="🍁", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

STEPS = ["캐릭터 조회", "장비·헥사·심볼·유니온 불러오기", "칸 59개 · 특징 482개로 변환",
         "마스킹 오토인코더로 칸마다 기대값 계산", "비슷한 캐릭터와 비교"]
EQUIP_ORDER = ["반지1", "반지2", "반지3", "반지4", "예비 특수 반지",
               "모자", "얼굴장식", "눈장식", "귀고리", "펜던트",
               "펜던트2", "상의", "하의", "신발", "장갑",
               "망토", "어깨장식", "벨트", "무기", "보조무기",
               "엠블렘", "포켓 아이템", "기계 심장", "훈장", "뱃지"]
NOW = "now"   # preprocess.character가 읽는 원본 키의 날짜 자리 (최신 데이터)


# ---------------- 불러오기 (한 번만) ----------------
@st.cache_resource
def load_ref():
    groups = json.load(open("main_groups.json", encoding="utf-8"))
    z = np.load("app_ref.npz")      # 닉네임 없는 참고 데이터: 전투력 + 스펙 요약 4개
    df = pd.DataFrame({c: z[f"ref_{c}"] for c in ("cp", "sf", "hexa", "sym", "union")})
    return groups, df


@st.cache_resource
def load_model():
    return M.load()


# ---------------- API ----------------
def fetch(name):
    r = collect.call("/id", character_name=name)
    if "_err" in r:
        return None, f"닉네임을 찾지 못했어요 ({r['_err'][:40]})"
    ocid = r["ocid"]
    paths = {"basic": "/character/basic", "stat": "/character/stat",
             "item": "/character/item-equipment", **collect.SNAP_ENDPOINTS}
    with ThreadPoolExecutor(8) as ex:
        futs = {k: ex.submit(collect.call, p, ocid=ocid) for k, p in paths.items()}
        got = {k: f.result() for k, f in futs.items()}
    raw = {}
    for k, b in got.items():
        if "_err" in b:
            if k in collect.OPTIONAL:
                b = {}
            else:
                return None, f"{k} 정보를 불러오지 못했어요 ({b['_err'][:40]})"
        raw[f"{k}|{NOW}"] = b
    return {"ocid": ocid, "raw": raw}, None


def exp_history(ocid, days=7):
    ds = [(date.today() - timedelta(days=i)).isoformat() for i in range(days, 0, -1)]
    with ThreadPoolExecutor(7) as ex:
        bodies = list(ex.map(lambda d: collect.call("/character/basic", ocid=ocid, date=d), ds))
    rows = []
    for d, b in zip(ds, bodies):
        p = collect.level_progress(b) if "_err" not in b else None
        if p is not None:
            rows.append({"날짜": d[5:], "레벨": round(p, 3)})
    return pd.DataFrame(rows)


# ---------------- 특징 ----------------
def to_vector(c, feats):
    out = []
    for k in feats:
        if "|" in k:
            p, q = k.split("|", 1)
            if p == "헥사":
                v = c["hexa"].get(q, 0)
            elif p == "심볼":
                v = c["symbol"].get(q, 0)
            else:
                v = c["equip"].get(p, {}).get(q, 0)
        else:
            v = 0
            for kind in ("hyper", "ability", "hexa_stat", "union_level", "raider", "artifact", "champion"):
                if k in c[kind]:
                    v = c[kind][k]
                    break
        out.append(float(v))
    return np.array(out, dtype=float)


def spec_summary(x, feats):
    v = dict(zip(feats, x))
    worn = sum(v.get(f"{s}|착용", 0) for s in preprocess.SLOTS)
    sf = sum(v.get(f"{s}|스타포스", 0) for s in preprocess.SLOTS) / max(1.0, worn)
    hexa = sum(val for k, val in v.items() if k.startswith("헥사|"))
    sym = sum(val for k, val in v.items() if k.startswith("심볼|"))
    return {"sf": sf, "hexa": hexa, "sym": sym, "union": v.get("유니온_레벨", 0)}


# ---------------- 화면 ----------------
st.markdown(ui.hero(), unsafe_allow_html=True)
c1, c2 = st.columns([5, 1])
with c1:
    name = st.text_input("닉네임", value=st.session_state.get("last_name", ""), placeholder="캐릭터 닉네임을 입력하세요",
                         label_visibility="collapsed")
with c2:
    go = st.button("진단하기", type="primary")

if go and name.strip():
    name = name.strip()
    st.session_state["last_name"] = name
    groups, df = load_ref()
    feats = groups["features"]
    box = st.container(border=True)
    steps_ph = box.empty()
    bar_ph = box.empty()

    def step(i):
        steps_ph.markdown(ui.steps_html(STEPS, i), unsafe_allow_html=True)

    step(0)
    got, err = fetch(name)
    if err:
        st.error(err)
        st.stop()
    step(1)
    raw = got["raw"]
    basic, stat = raw[f"basic|{NOW}"], raw[f"stat|{NOW}"]
    n, _ = collect.pick_boss(raw[f"item|{NOW}"])
    if not n:
        st.error("장비 정보가 없어요.")
        st.stop()
    hist = exp_history(got["ocid"])
    now_p = collect.level_progress(basic)
    if now_p is not None:
        hist = pd.concat([hist, pd.DataFrame([{"날짜": "오늘", "레벨": round(now_p, 3)}])], ignore_index=True)

    step(2)
    c = preprocess.character(raw, {"best_date": NOW, "boss_preset": n})
    x = to_vector(c, feats)

    step(3)
    prog = bar_ph.progress(0.0, text="칸마다 가리고 기대값 계산 중")
    try:
        model = load_model()
    except Exception as ex:
        st.error(f"모델을 불러오지 못했어요: {ex}")
        st.code("\n".join(M.LOG) or "(기록 없음)")
        st.stop()

    def on_cell(i, total, cell_name):
        prog.progress((i + 1) / total, text=f"{cell_name} 가리고 예측 ({i + 1}/{total})")
        time.sleep(0.02)      # 화면에서 진행이 보이도록 조금 늦춤 (계산 결과와 무관)

    cells = M.cell_scores(model, x, groups, on_cell=on_cell)

    step(4)
    cp = collect.cp_of(stat)
    lo, hi = cp * 0.9, cp * 1.1
    sim = df[(df["cp"] >= lo) & (df["cp"] <= hi)]
    if len(sim) < 30:
        sim = df[(df["cp"] >= cp * 0.8) & (df["cp"] <= cp * 1.2)]
    mine = spec_summary(x, feats)
    ref = {k: float(sim[k].mean()) if len(sim) else 0.0 for k in mine}
    time.sleep(0.3)
    step(len(STEPS))
    bar_ph.empty()

    st.session_state["result"] = dict(
        info=dict(name=basic.get("character_name", name), world=basic.get("world_name", ""),
                  job=basic.get("character_class", ""), guild=basic.get("character_guild_name") or "",
                  level=basic.get("character_level", 0), exp_rate=float(basic.get("character_exp_rate") or 0),
                  image=basic.get("character_image", ""), cp=cp,
                  cp_top=float((df["cp"] > cp).mean() * 100), n_ref=len(df)),
        mine=mine, ref=ref, n_sim=len(sim), cells=cells, hist=hist)

res = st.session_state.get("result")
if res:
    st.markdown(ui.char_card(res["info"]), unsafe_allow_html=True)

    m, r = res["mine"], res["ref"]
    st.markdown(f'<div class="meta-sec">스펙 한눈에 보기<small>전투력이 비슷한 레테 {res["n_sim"]:,}명 평균과 비교</small></div>',
                unsafe_allow_html=True)
    st.markdown(ui.spec_cards([
        dict(title="평균 스타포스 (장비 25칸)", mine=m["sf"], ref=r["sf"], unit="성", dp=1),
        dict(title="헥사 코어 레벨 합", mine=m["hexa"], ref=r["hexa"], unit="Lv"),
        dict(title="심볼 레벨 합", mine=m["sym"], ref=r["sym"], unit="Lv"),
        dict(title="유니온 레벨", mine=m["union"], ref=r["union"]),
    ]), unsafe_allow_html=True)

    cells = sorted(res["cells"], key=lambda t: -t["score"])
    top = cells[:5]
    rows = []
    for i, t in enumerate(top, 1):
        sc = max(abs(t["expected"]), abs(t["actual"]), 1e-9) * 1.1
        rows.append(dict(rank=i, slot=t["label"], item=t["item"], expected=round(t["expected"], 1),
                         actual=round(t["actual"], 1), score=t["score"],
                         exp_pct=abs(t["expected"]) / sc * 100, act_pct=abs(t["actual"]) / sc * 100))
    st.markdown('<div class="meta-sec">부족한 부위 TOP 5<small>마스킹 오토인코더가 다른 칸을 보고 예측한 기대값보다 낮은 칸</small></div>',
                unsafe_allow_html=True)
    st.markdown(ui.weak_cards(rows), unsafe_allow_html=True)

    vmax = max([t["score"] for t in cells] + [1e-9])
    rank = {t["label"]: i for i, t in enumerate(top, 1)}
    eq = {t["label"]: t["score"] for t in cells if t["kind"] == "equip"}
    other = [(t["label"], t["score"]) for t in cells if t["kind"] != "equip"]
    left, right = st.columns([3, 2])
    with left:
        st.markdown('<div class="meta-sec">장비창 부족 지도</div>', unsafe_allow_html=True)
        st.markdown('<div class="meta-card">' + ui.equip_map(EQUIP_ORDER, eq, rank, vmax) + ui.legend() + "</div>",
                    unsafe_allow_html=True)
    with right:
        st.markdown('<div class="meta-sec">헥사 · 심볼 · 유니온</div>', unsafe_allow_html=True)
        st.markdown('<div class="meta-card">' + ui.chip_map(sorted(other, key=lambda t: -t[1]), rank, vmax) + "</div>",
                    unsafe_allow_html=True)
        h = res["hist"]
        if len(h) >= 2:
            gain = (h["레벨"].iloc[-1] - h["레벨"].iloc[0]) * 100
            st.markdown(f'<div class="meta-sec">최근 7일 성장<small>{h["날짜"].iloc[0]} → {h["날짜"].iloc[-1]} · '
                        f'경험치 <b style="color:#D45A78;">+{gain:.2f}%</b></small></div>', unsafe_allow_html=True)
            lo, hi = float(h["레벨"].min()), float(h["레벨"].max())
            pad = max((hi - lo) * 0.2, 0.01)
            base = alt.Chart(h).encode(
                x=alt.X("날짜:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("레벨:Q", title=None, scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False),
                        axis=alt.Axis(format=".2f", tickCount=4)),
                tooltip=["날짜", alt.Tooltip("레벨:Q", format=".3f", title="레벨.경험치")])
            area = base.mark_area(color="#FDE7EB", opacity=0.9).encode(y2=alt.datum(lo - pad))
            line = base.mark_line(color="#D45A78", strokeWidth=3)
            pts = base.mark_point(color="#D45A78", filled=True, size=70)
            chart = (area + line + pts).properties(height=230)
            try:
                st.altair_chart(chart, use_container_width=True)
            except TypeError:
                st.altair_chart(chart)

    st.markdown('<div class="meta-foot">넥슨 OPEN API 실시간 조회 · 학습 데이터: 레테 Lv.280 이상 8,873명 (2026년 11월)</div>',
                unsafe_allow_html=True)

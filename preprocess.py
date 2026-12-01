"""
META 전처리 v0: 수집 원본 -> 캐릭터 x 특징 표 + 칸(가리기 단위) 정의

  python preprocess.py pilot     # 시험 수집 (data_snap, snap_pool.csv)  -> pilot_features.csv, pilot_groups.json
  python preprocess.py main      # 본 수집   (data_main, main_pool.csv)  -> main_features.csv,  main_groups.json

collect.py와 같은 폴더에서 실행한다. API는 호출하지 않는다. 표준화는 하지 않는다 (학습 데이터 기준으로 모델 단계에서).
결과 확인용으로 {pilot|main}_preprocess_report.txt 를 남긴다 (해석 못 한 문구, 본인 캐릭터 특징값).
"""
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

SOURCES = {
    "pilot": {"dir": "data_snap", "pool": "snap_pool.csv"},
    "main": {"dir": "data_main", "pool": "main_pool.csv"},
}
LV_MIN = 280                 # 본 수집 기준과 맞춤 (시험 수집의 275~279는 제외)
MY_CHARS = ["앤레요"]

GRADE = {"레어": 1, "에픽": 2, "유니크": 3, "레전드리": 4}
CHAMP_GRADE = {"C": 1, "B": 2, "A": 3, "S": 4, "SS": 5, "SSS": 6}

# ---------- 장비 25칸 (시험 수집 점검에서 확인한 부위 이름) ----------
SLOTS = ["무기", "보조무기", "엠블렘", "모자", "상의", "하의", "어깨장식", "장갑", "신발", "망토",
         "벨트", "얼굴장식", "눈장식", "귀고리", "펜던트", "펜던트2", "반지1", "반지2", "반지3", "반지4",
         "예비 특수 반지", "포켓 아이템", "기계 심장", "훈장", "뱃지"]

# 잠재·에디 문구 해석 규칙: (정규식, 옵션 키). 숫자는 마지막 괄호 그룹
LINE_RULES = [
    (r"^INT \+(\d+)%$", "INT%"), (r"^INT \+(\d+)$", "INT"),
    (r"^마력 \+(\d+)%$", "마력%"), (r"^마력 \+(\d+)$", "마력"),
    (r"^올스탯 \+(\d+)%$", "올스탯%"), (r"^올스탯 \+(\d+)$", "올스탯"),
    (r"^보스 몬스터 데미지 \+(\d+)%$", "보공%"), (r"^몬스터 방어율 무시 \+(\d+)%$", "방무%"),
    (r"^데미지 \+(\d+)%$", "데미지%"), (r"^크리티컬 데미지 \+(\d+)%$", "크뎀%"),
    (r"^크리티컬 확률 \+(\d+)%$", "크확%"), (r"^스킬 재사용 대기시간 -(\d+)초$", "쿨감초"),
    (r"^캐릭터 기준 \d+레벨 당 INT \+(\d+)$", "레벨당INT"),
    (r"^공격력 \+(\d+)$", "공격력"), (r"^공격력 \+(\d+)%$", "공격력%"),
]
LINE_RULES = [(re.compile(p), k) for p, k in LINE_RULES]
POT_KEYS = ["INT%", "올스탯%", "마력%", "보공%", "방무%", "데미지%", "크뎀%", "쿨감초", "레벨당INT"]
ADD_KEYS = ["INT%", "마력", "마력%", "INT", "올스탯%", "크확%", "레벨당INT", "공격력"]
ADDOPT_KEYS = [("int", "추옵_INT"), ("magic_power", "추옵_마력"), ("all_stat", "추옵_올스탯%"),
               ("boss_damage", "추옵_보공%"), ("damage", "추옵_데미지%")]
BASE_KEYS = [("int", "기본_INT"), ("magic_power", "기본_마력")]
SLOT_FEATS = (["착용", "이벤트장비", "스타포스", "잠재등급", "에디등급"]
              + [f"잠재_{k}" for k in POT_KEYS] + ["잠재_무의미줄"]
              + [f"에디_{k}" for k in ADD_KEYS] + ["에디_무의미줄"]
              + [n for _, n in ADDOPT_KEYS] + [n for _, n in BASE_KEYS])

# 장비 외 문구(어빌리티·공격대·아티팩트·챔피언 휘장 등) 공통 해석: 앞에 있는 규칙이 우선
STAT_WORDS = [("재사용 대기시간", "재사용"), ("상태 이상", "상태이상추뎀"), ("상태이상", "상태이상추뎀"),
              ("보스 몬스터", "보공"), ("방어율 무시", "방무"), ("크리티컬 데미지", "크뎀"),
              ("크리티컬 확률", "크확"), ("지속 시간", "벞지"), ("지속시간", "벞지"),
              ("올스탯", "올스탯"), ("마력", "마력"), ("INT", "INT"), ("데미지", "데미지")]
ABILITY_KEYS = ["재사용", "보공", "상태이상추뎀", "마력", "벞지", "크확"]
NUM = re.compile(r"(\d+(?:\.\d+)?)\s*(%?)")


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def jload(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


UNPARSED = defaultdict(Counter)       # 출처별로 해석 못 한 문구


def parse_line(text):
    for rx, key in LINE_RULES:
        m = rx.match(text)
        if m:
            return key, float(m.groups()[-1])
    return None, 0.0


def parse_stat_text(text, src):
    """'보스 몬스터 공격 시 데미지 20% 증가' -> ('보공%', 20). 해석 못 하면 (None, 0)"""
    m = NUM.search(text or "")
    key = next((k for w, k in STAT_WORDS if w in (text or "")), None)
    if not m or not key:
        UNPARSED[src][re.sub(r"\d+(\.\d+)?", "#", text or "")] += 1
        return None, 0.0
    return key + ("%" if m.group(2) else ""), float(m.group(1))


# ---------- 장비 ----------
def is_event(x):
    nm = x.get("item_name") or ""
    if "도전자" in nm:
        return True
    return ("도미네이터" in nm and not x.get("additional_potential_option_grade")
            and _int(x.get("starforce")) == 15)


def slot_features(x):
    f = dict.fromkeys(SLOT_FEATS, 0.0)
    if x is None:
        return f
    f["착용"] = 1.0
    f["이벤트장비"] = float(is_event(x))
    f["스타포스"] = _int(x.get("starforce"))
    f["잠재등급"] = GRADE.get(x.get("potential_option_grade"), 0)
    f["에디등급"] = GRADE.get(x.get("additional_potential_option_grade"), 0)
    for pre, keys, tag in (("potential_option_", POT_KEYS, "잠재"),
                           ("additional_potential_option_", ADD_KEYS, "에디")):
        for i in (1, 2, 3):
            t = x.get(f"{pre}{i}")
            if not t:
                continue
            k, v = parse_line(t)
            if k in keys:
                f[f"{tag}_{k}"] += v
            else:
                f[f"{tag}_무의미줄"] += 1           # 드롭률 등 레테에게 의미 없는 옵션
                if k is None:
                    UNPARSED[f"{tag} 문구(무의미로 처리)"][re.sub(r"\d+", "#", t)] += 1
    ao, bo = x.get("item_add_option") or {}, x.get("item_base_option") or {}
    for k, n in ADDOPT_KEYS:
        f[n] = _num(ao.get(k))
    for k, n in BASE_KEYS:
        f[n] = _num(bo.get(k))
    return f


# ---------- 장비 외 ----------
def hexa_levels(b):
    return {h.get("hexa_core_name"): _int(h.get("hexa_core_level"))
            for h in b.get("character_hexa_core_equipment", []) if h.get("hexa_core_name")}


def symbol_levels(b):
    return {s.get("symbol_name"): _int(s.get("symbol_level"))
            for s in b.get("symbol", []) if s.get("symbol_name")}


def hyper_features(b):
    n = str(b.get("use_preset_no") or "1")
    out = {}
    for s in b.get(f"hyper_stat_preset_{n}") or []:
        if s.get("stat_type"):
            out[f"하이퍼_{s['stat_type']}"] = _int(s.get("stat_level"))
    return out


def ability_features(b):
    out = {f"어빌_{k}": 0.0 for k in ABILITY_KEYS}
    out["어빌_등급"] = GRADE.get(b.get("ability_grade"), 0)
    for a in b.get("ability_info") or []:
        k, v = parse_stat_text(a.get("ability_value"), "어빌리티")
        if k is None:
            continue
        k = k.rstrip("%")
        if k in ABILITY_KEYS:
            out[f"어빌_{k}"] += v
    return out


def hexa_stat_features(b):
    out = Counter()
    for key in ("character_hexa_stat_core", "character_hexa_stat_core_2", "character_hexa_stat_core_3"):
        for c in b.get(key) or []:
            for nk, lk in (("main_stat_name", "main_stat_level"), ("sub_stat_name_1", "sub_stat_level_1"),
                           ("sub_stat_name_2", "sub_stat_level_2")):
                if c.get(nk):
                    out[f"헥사스탯_{c[nk]}"] += _int(c.get(lk))
    return dict(out)


def text_features(texts, prefix, src):
    out = Counter()
    for t in texts:
        k, v = parse_stat_text(t, src)
        if k:
            out[f"{prefix}_{k}"] += v
    return dict(out)


def raider_features(b):
    texts = list(b.get("union_raider_stat") or []) + list(b.get("union_occupied_stat") or [])
    return text_features(texts, "공격대", "유니온 공격대")


def artifact_features(b, union):
    out = {"아티팩트_레벨": _int(union.get("union_artifact_level"))}
    out.update(text_features([e.get("name") for e in b.get("union_artifact_effect") or []],
                             "아티팩트", "아티팩트 효과"))
    return out


def champion_features(b):
    ch = b.get("union_champion") or []
    grades = [CHAMP_GRADE.get(c.get("champion_grade"), 0) for c in ch]
    out = {"챔피언_수": len(ch), "챔피언_등급합": sum(grades), "챔피언_최고등급": max(grades, default=0)}
    out.update(text_features([s.get("stat") for s in b.get("champion_badge_total_info") or []],
                             "챔피언휘장", "챔피언 휘장"))
    return out


# ---------- 한 캐릭터 ----------
def character(raw, st):
    d = st["best_date"]
    g = lambda k: raw.get(f"{k}|{d}") or {}
    it = g("item")
    boss = {x.get("item_equipment_slot"): x for x in it.get(f"item_equipment_preset_{st['boss_preset']}") or []}
    for s in boss:
        if s not in SLOTS:
            UNPARSED["예상 밖의 장비 부위"][s] += 1
    return {
        "equip": {s: slot_features(boss.get(s)) for s in SLOTS},
        "hexa": hexa_levels(g("hexa")),
        "symbol": symbol_levels(g("symbol")),
        "hyper": hyper_features(g("hyper")),
        "ability": ability_features(g("ability")),
        "hexa_stat": hexa_stat_features(g("hexa_stat")),
        "union_level": {"유니온_레벨": _int(g("union").get("union_level"))},
        "raider": raider_features(g("union_raider")),
        "artifact": artifact_features(g("union_artifact"), g("union")),
        "champion": champion_features(g("union_champion")),
        "level": _int(g("basic").get("character_level")),
    }


# ---------- 전체 ----------
def main(which):
    src = SOURCES[which]
    with open(src["pool"], encoding="utf-8-sig", newline="") as f:
        pool = [r for r in csv.DictReader(f) if int(r["level"]) >= LV_MIN]
    pilot = {(r["world"], r["name"]) for r in csv.DictReader(open(SOURCES["pilot"]["pool"], encoding="utf-8-sig"))} \
        if os.path.exists(SOURCES["pilot"]["pool"]) else set()

    rows = []
    for r in pool:
        key = f"{r['world']}_{r['name']}"
        st = jload(f"{src['dir']}/state/{key}.json", {})
        if st.get("status") != "done":
            continue
        raw = jload(f"{src['dir']}/raw/{key}.json", {})
        rows.append((r, st, character(raw, st)))
    if not rows:
        print("완료된 캐릭터가 없습니다.")
        return

    # 칸 정의: 장비 25칸은 고정, 헥사·심볼은 코어·심볼마다 1칸, 나머지는 묶음 1칸
    hexa_names = sorted({k for _, _, c in rows for k in c["hexa"]})
    sym_names = sorted({k for _, _, c in rows for k in c["symbol"]})
    groups = []
    for s in SLOTS:
        groups.append({"name": f"장비:{s}", "kind": "equip", "cols": [f"{s}|{k}" for k in SLOT_FEATS]})
    for h in hexa_names:
        groups.append({"name": f"헥사:{h}", "kind": "hexa", "cols": [f"헥사|{h}"]})
    for s in sym_names:
        groups.append({"name": f"심볼:{s}", "kind": "symbol", "cols": [f"심볼|{s}"]})
    for kind, label in (("hyper", "하이퍼스탯"), ("ability", "어빌리티"), ("hexa_stat", "헥사 스탯"),
                        ("union_level", "유니온 레벨"), ("raider", "유니온 공격대"),
                        ("artifact", "아티팩트"), ("champion", "유니온 챔피언")):
        cols = sorted({k for _, _, c in rows for k in c[kind]})
        if kind == "ability":
            cols = ["어빌_등급"] + [f"어빌_{k}" for k in ABILITY_KEYS]
        groups.append({"name": label, "kind": kind, "cols": cols})

    feat_cols = [c for gr in groups for c in gr["cols"]]
    meta_cols = ["world", "name", "ocid", "level", "cp", "date", "mine", "pilot"]

    def vector(c):
        v = {}
        for s in SLOTS:
            for k, x in c["equip"][s].items():
                v[f"{s}|{k}"] = x
        for h in hexa_names:
            v[f"헥사|{h}"] = c["hexa"].get(h, 0)
        for s in sym_names:
            v[f"심볼|{s}"] = c["symbol"].get(s, 0)
        for kind in ("hyper", "ability", "hexa_stat", "union_level", "raider", "artifact", "champion"):
            v.update(c[kind])
        return [v.get(k, 0) for k in feat_cols]

    with open(f"{which}_features.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(meta_cols + feat_cols)
        for r, st, c in rows:
            meta = [r["world"], r["name"], st.get("ocid"), c["level"], st.get("cp"), st.get("best_date"),
                    int(r["name"] in MY_CHARS), int((r["world"], r["name"]) in pilot)]
            w.writerow(meta + [round(x, 4) if isinstance(x, float) else x for x in vector(c)])
    with open(f"{which}_groups.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta_cols, "features": feat_cols, "groups": groups,
                   "excluded_from_input": ["level", "cp"]}, f, ensure_ascii=False, indent=1)

    # ---------- 확인용 보고서 ----------
    out = open(f"{which}_preprocess_report.txt", "w", encoding="utf-8")

    def p(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        out.write(s + "\n")

    p(f"[{which}] 캐릭터 {len(rows)}명 · 특징 {len(feat_cols)}개 · 칸 {len(groups)}개")
    p("칸 종류별:", dict(Counter(gr["kind"] for gr in groups)))
    for gr in groups:
        if gr["kind"] not in ("equip", "hexa", "symbol"):
            p(f"  {gr['name']} ({len(gr['cols'])}개): {gr['cols']}")

    # 거의 항상 0인 특징 (정보가 없는 열)
    X = [vector(c) for _, _, c in rows]
    nz = [sum(1 for x in X if x[j]) / len(X) for j in range(len(feat_cols))]
    dead = [feat_cols[j] for j in range(len(feat_cols)) if nz[j] < 0.01]
    p(f"\n값이 있는 캐릭터가 1% 미만인 특징 {len(dead)}개 (모델 단계에서 뺄 후보):")
    for k in dead[:80]:
        p(f"  {k}")

    p("\n해석하지 않은 문구 (잠재·에디는 '무의미 줄'로 처리됨 / 장비 외 항목은 특징에서 빠짐)")
    p("  -> 레테에게 의미 있는 옵션이 여기 섞여 있으면 규칙을 보완해야 함")
    if not UNPARSED:
        p("  없음")
    for s, cnt in UNPARSED.items():
        p(f"  [{s}] {sum(cnt.values())}건, 종류 {len(cnt)}개")
        for t, n in cnt.most_common(15):
            p(f"    {n:6d}  {t}")

    for r, st, c in rows:
        if r["name"] not in MY_CHARS:
            continue
        p(f"\n본인 캐릭터 {r['name']} (값이 0이 아닌 특징만)")
        v = dict(zip(feat_cols, vector(c)))
        for gr in groups:
            vals = {k.split("|")[-1]: v[k] for k in gr["cols"] if v[k]}
            if vals:
                p(f"  {gr['name']}: {vals}")
    out.close()
    print(f"\n-> {which}_features.csv, {which}_groups.json, {which}_preprocess_report.txt")


if __name__ == "__main__":
    which = (sys.argv[1:] or [""])[0]
    if which not in SOURCES:
        print(__doc__)
    else:
        main(which)
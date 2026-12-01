"""
META 스냅샷 본 수집 (레테 · Lv.280 이상 · 주간 최대 전투력 5천만 이상 · 일반 서버 전체)

  python collect.py pool        # 후보 2만 명 추출 -> main_pool.csv
                                #   snap_pool_all.csv(11/19 랭킹 전체 후보)가 있으면 랭킹을 다시 훑지 않고 거기서 뽑는다
  python collect.py run [N]     # 수집. N을 주면 앞에서 N명만 (시험용). 끊겨도 같은 명령으로 이어받기
  python collect.py stats       # 진행 상황, 탈락 사유별 인원, 레벨 구간별 결과, 전투력 분포
  python collect.py build       # main_chars.csv(캐릭터 요약) + main_items.csv(보스 프리셋 부위별)

시험 수집(data_snap/, snap_*.csv)은 건드리지 않는다. 본 수집은 data_main/, main_*.csv에 따로 저장한다.

config.py (API_KEY, BASE)와 같은 폴더에서 실행한다.
API 응답은 가공하지 않고 data_main/raw에 원본 그대로 저장한다 -> 전처리를 바꿔도 다시 수집할 필요 없음.
"""
import csv
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import requests

from config import API_KEY, BASE

# ================= 설정 =================
SNAP_END = date(2026, 11, 19)        # 스냅샷 주 = 11/13(목) ~ 11/19(수). 날짜가 지나도 고정
CLASS = "레테"                        # 랭킹의 class_name 또는 sub_class_name
WORLD_TYPE = 0                       # 0 = 일반 서버 전체, 1 = 에오스·핼리오스
LV_MIN = 280                         # 이 레벨 이상만 후보로
CP_MIN = 50_000_000                  # 주간 최대 전투력 5천만 이상
SCREEN_RATIO = 0.7                   # 마지막 날 전투력이 CP_MIN x 0.7 미만이면 나머지 6일 조회 생략
REQUIRE_ACTIVITY = True              # 4주 전보다 레벨·경험치가 올랐어야 통과 (방치 부캐 제외)
POOL_N = 20000                       # 수집할 후보 수 (레벨 5구간별 인원 비례 + 최소 인원 보장)
MIN_PER_BAND = 300                   # 구간별 최소 인원 (구간 인원이 이보다 적으면 전원)
SEED = 0                             # 같은 시드면 같은 후보가 뽑힘
MY_CHARS = ["앤레요"]                 # 본인 캐릭터 닉네임. 예: ["닉네임"] -> 반드시 포함, 나중에 테스트 전용
RATE_PER_SEC = 25                    # 초당 호출 수. 429가 자주 뜨면 내리기
WORKERS = 20                         # 동시에 처리할 캐릭터 수
MAX_PAGES = 5000                     # 랭킹 안전장치
# ========================================

DAYS = [(SNAP_END - timedelta(days=6 - d)).isoformat() for d in range(7)]
ACT_DATE = (SNAP_END - timedelta(days=28)).isoformat()
DIR = "data_main"                    # 본 수집 원본 폴더 (시험 수집은 data_snap)
POOL_ALL = "snap_pool_all.csv"       # 11/19 랭킹의 전체 후보 (한 번 만들면 재사용)
POOL_FILE = "main_pool.csv"          # 본 수집 대상
PILOT_POOL = "snap_pool.csv"         # 시험 수집 대상 -> 여기 있던 캐릭터는 pilot=1 (나중에 테스트에서 제외)
OUT = "main"                         # build 결과: main_chars.csv, main_items.csv
HEADERS = {"x-nxopen-api-key": API_KEY}

STAT_KEYS = ["전투력", "스타포스", "어센틱포스", "보스 몬스터 데미지", "방어율 무시",
             "크리티컬 데미지", "데미지", "공격력", "마력"]
HEXA_TYPES = ["스킬 코어", "마스터리 코어", "강화 코어", "공용 코어"]
GRADE = {"레어": 1, "에픽": 2, "유니크": 3, "레전드리": 4}
CHAMP_GRADE = {"C": 1, "B": 2, "A": 3, "S": 4, "SS": 5, "SSS": 6}
DROP = re.compile(r"아이템 드롭률\s*\+(\d+)%")

# 최대 전투력 날짜 기준으로 원본을 저장할 엔드포인트 (링크 스킬, V매트릭스 제외)
SNAP_ENDPOINTS = {
    "basic": "/character/basic",
    "setfx": "/character/set-effect",
    "hexa": "/character/hexamatrix",
    "hexa_stat": "/character/hexamatrix-stat",
    "symbol": "/character/symbol-equipment",
    "hyper": "/character/hyper-stat",
    "ability": "/character/ability",
    "union": "/user/union",
    "union_raider": "/user/union-raider",
    "union_artifact": "/user/union-artifact",
    "union_champion": "/user/union-champion",
}
# "데이터 없음"(4xx)이어도 빈 값으로 통과시키는 항목
OPTIONAL = {"union_champion"}
FINAL = ("done", "bad", "screen_fail", "hunt", "inactive", "api_fail")
LABEL = {"done": "완료", "screen_fail": f"전투력 {CP_MIN / 1e8:.1f}억 미만",
         "hunt": "보스 프리셋 아님", "inactive": "4주간 성장 없음",
         "bad": "닉네임 조회 실패", "api_fail": "필수 항목 조회 불가(4xx)", "대기": "진행 중/대기"}

os.makedirs(f"{DIR}/state", exist_ok=True)
os.makedirs(f"{DIR}/raw", exist_ok=True)


# ---------- 파일 ----------
def jload(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def jsave(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


# ---------- API 호출 (전체 속도 제한 공유) ----------
class Limiter:
    def __init__(self, rate):
        self.iv, self.next, self.lock = 1.0 / rate, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.iv
        if t > now:
            time.sleep(t - now)


LIM = Limiter(RATE_PER_SEC)


def call(path, **params):
    """성공하면 응답 JSON, 실패하면 {"_err": "상태코드 내용"}. 429·5xx·네트워크 오류는 5번까지 재시도."""
    err = "retry_failed"
    for attempt in range(5):
        LIM.wait()
        try:
            r = requests.get(BASE + path, headers=HEADERS, params=params, timeout=20)
        except requests.RequestException as e:
            err = f"network {e}"
            time.sleep(1 + attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (401, 403):
            print(f"\n인증 오류 {r.status_code}: API 키를 확인하세요. {r.text[:120]}", flush=True)
            os._exit(1)
        err = f"{r.status_code} {r.text[:100]}"
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        break
    return {"_err": err}


def is_4xx(err):
    return err[:1] == "4" and not err.startswith("429")


# ---------- 응답 해석 ----------
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def parse_stat(b):
    return {s["stat_name"]: s["stat_value"] for s in (b or {}).get("final_stat", [])}


def cp_of(b):
    return _int(parse_stat(b).get("전투력"))


def level_progress(b):
    try:
        return float(b["character_level"]) + float(b["character_exp_rate"]) / 100
    except (KeyError, TypeError, ValueError):
        return None


def item_metrics(items):
    drop = 0
    for i in items:
        for p in ("potential_option_", "additional_potential_option_"):
            for n in (1, 2, 3):
                m = DROP.search(i.get(f"{p}{n}") or "")
                if m:
                    drop += int(m.group(1))
    return {
        "drop_sum": drop,
        "starforce_sum": sum(_int(i.get("starforce")) for i in items),
        "pot_score": sum(GRADE.get(i.get("potential_option_grade"), 0) for i in items),
        "add_pot_score": sum(GRADE.get(i.get("additional_potential_option_grade"), 0) for i in items),
    }


def pick_boss(item_body):
    """보스 프리셋 = 아이템 드롭률 합이 가장 낮은 프리셋 (동점이면 스타포스 높음 -> 잠재 점수 높음)"""
    ps = {}
    for n in (1, 2, 3):
        items = item_body.get(f"item_equipment_preset_{n}") or []
        if items:
            ps[n] = item_metrics(items)
    if not ps:
        return None, None
    return min(ps.items(), key=lambda kv: (kv[1]["drop_sum"], -kv[1]["starforce_sum"],
                                           -(kv[1]["pot_score"] + kv[1]["add_pot_score"])))


# ---------- 1) 후보 풀 ----------
def is_job(x, name):
    """랭킹의 class_name은 직업 계열(예: 초월자)일 수 있어 sub_class_name도 함께 본다."""
    return name in (x.get("class_name"), x.get("sub_class_name"))


def rank_page(page, cls=None):
    p = dict(date=SNAP_END.isoformat(), world_type=WORLD_TYPE, page=page)
    if cls:
        p["class"] = cls
    return call("/ranking/overall", **p)


def find_class_param(name, max_pages=1500):
    """전체 랭킹에서 이 직업을 한 명 찾은 뒤, 랭킹 API의 직업 필터(class) 값을 알아낸다."""
    hit, page = None, 0
    for page in range(1, max_pages + 1):
        b = rank_page(page)
        if "_err" in b:
            print(f"  랭킹 {page}페이지 오류: {b['_err']}")
            return None
        rk = b.get("ranking") or []
        if not rk:
            break
        hit = next((x for x in rk if is_job(x, name)), None)
        if hit:
            break
    if not hit:
        print(f"  [{name}] 전체 랭킹에서 찾지 못했습니다. 직업명 표기를 확인하세요.")
        return None

    cn, sc = hit.get("class_name") or "", hit.get("sub_class_name") or ""
    print(f"  [{name}] 랭킹 표기: class_name={cn!r}, sub_class_name={sc!r} ({page}페이지에서 발견)")
    cands = [f"{cn}-{sc}" if cn and sc else "", f"{cn}-{cn}" if cn else "",
             f"{sc}-{sc}" if sc else "", cn, sc]
    for c in dict.fromkeys(c for c in cands if c):
        rk = rank_page(1, c).get("ranking") or []
        if rk and all(is_job(x, name) for x in rk):
            print(f"  [{name}] 직업 필터 값 = {c!r}")
            return c
    print(f"  [{name}] 직업 필터 값을 찾지 못했습니다 -> 전체 랭킹을 훑습니다 (느림)")
    return None


def scan(name, cls):
    """직업 필터가 있으면 그 직업 랭킹만, 없으면 전체 랭킹을 LV_MIN까지 훑는다. 중복은 한 번만."""
    rows, seen, dup, page, t0 = [], set(), 0, 1, time.time()
    while page <= MAX_PAGES:
        b = rank_page(page, cls)
        if "_err" in b:
            print(f"  랭킹 {page}페이지 오류: {b['_err']}")
            return None
        rk = b.get("ranking") or []
        if not rk:
            break
        for x in rk:
            if is_job(x, name) and x["character_level"] >= LV_MIN:
                k = (x["world_name"], x["character_name"])
                if k in seen:
                    dup += 1
                else:
                    seen.add(k)
                    rows.append(x)
        if page % 50 == 0:
            print(f"  {page}페이지 · Lv.{rk[-1]['character_level']} · {len(rows)}명 "
                  f"({(time.time() - t0) / 60:.1f}분)", flush=True)
        if rk[-1]["character_level"] < LV_MIN:
            break
        page += 1
    if dup:
        print(f"  중복으로 나온 캐릭터 {dup}건은 한 번만 셌습니다.")
    return rows


def band_of(level):
    return (int(level) // 5) * 5


def allocate(sizes, n, floor):
    """구간별 인원(sizes)에 비례해 n명을 나누되, 구간마다 최소 floor명(인원이 적으면 전원)을 보장한다."""
    n = min(n, sum(sizes.values()))
    fixed, free = {}, set(sizes)
    while True:
        left = n - sum(fixed.values())
        pop = sum(sizes[k] for k in free)
        share = {k: left * sizes[k] / pop for k in free} if pop else {}
        low = {k for k in free if share[k] < min(floor, sizes[k])}
        high = {k for k in free if share[k] > sizes[k]}
        if not low and not high:
            break
        for k in low:
            fixed[k] = min(floor, sizes[k])
        for k in high - low:
            fixed[k] = sizes[k]
        free -= low | high
    # 남은 구간은 비례 배분 (소수점은 큰 나머지 순으로 1명씩)
    quota = dict(fixed)
    left = n - sum(fixed.values())
    pop = sum(sizes[k] for k in free)
    exact = {k: left * sizes[k] / pop for k in free} if pop else {}
    for k in free:
        quota[k] = int(exact[k])
    for k in sorted(free, key=lambda k: exact[k] - int(exact[k]), reverse=True)[:left - sum(quota[k] for k in free)]:
        quota[k] += 1
    return quota


def pick(rows, n):
    rnd = random.Random(SEED)
    groups = {}
    for x in rows:
        groups.setdefault(band_of(x["character_level"]), []).append(x)
    for g in groups.values():
        rnd.shuffle(g)
    quota = allocate({k: len(v) for k, v in groups.items()}, n, MIN_PER_BAND)
    picked = [x for k in sorted(groups, reverse=True) for x in groups[k][:quota[k]]]
    rnd.shuffle(picked)          # 순서를 섞어서, run N(시험 수집)이 전체 구간을 대표하게
    return picked


def show_dist(rows):
    band = Counter((x["character_level"] // 5) * 5 for x in rows)
    print("  레벨 분포:", {f"{k}~{k + 4}": v for k, v in sorted(band.items(), reverse=True)})
    print("  서버 분포:", dict(Counter(x["world_name"] for x in rows).most_common()))


def pilot_keys():
    if not os.path.exists(PILOT_POOL):
        return set()
    with open(PILOT_POOL, encoding="utf-8-sig", newline="") as f:
        return {(r["world"], r["name"]) for r in csv.DictReader(f)}


def save_pool(path, rows):
    mine, pilot = set(MY_CHARS), pilot_keys()
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["world", "name", "level", "mine", "pilot"])
        w.writeheader()
        w.writerows({"world": x["world_name"], "name": x["character_name"],
                     "level": x["character_level"],
                     "mine": int(x["character_name"] in mine),
                     "pilot": int((x["world_name"], x["character_name"]) in pilot)} for x in rows)


def load_all():
    with open(POOL_ALL, encoding="utf-8-sig", newline="") as f:
        return [{"world_name": r["world"], "character_name": r["name"],
                 "character_level": int(r["level"])} for r in csv.DictReader(f)]


def make_pool():
    if os.path.exists(POOL_FILE):
        print(f"{POOL_FILE}이 이미 있습니다. 다시 만들려면 파일을 지우세요.")
        return

    if os.path.exists(POOL_ALL):
        rows = load_all()
        print(f"{POOL_ALL}에서 뽑습니다 (랭킹을 다시 훑지 않음, 전체 {len(rows)}명)")
    else:
        rows = scan(CLASS, find_class_param(CLASS))
        if rows is None:
            print("풀을 저장하지 않고 멈춥니다. 다시 실행하세요.")
            return
        save_pool(POOL_ALL, rows)
        print(f"{POOL_ALL}: {CLASS} 전체 {len(rows)}명")

    rows = [x for x in rows if x["character_level"] >= LV_MIN]
    if not rows:
        print(f"'{CLASS}' Lv.{LV_MIN} 이상 후보가 없습니다.")
        return
    print(f"Lv.{LV_MIN} 이상 {len(rows)}명")
    show_dist(rows)
    pick_and_save(rows)


def pick_and_save(rows):
    picked = pick(rows, POOL_N)

    # 본인 캐릭터는 추출과 상관없이 반드시 포함
    names, added = {x["character_name"] for x in picked}, []
    for me in MY_CHARS:
        hit = next((x for x in rows if x["character_name"] == me), None)
        if hit is None:
            print(f"  ! 본인 캐릭터 '{me}'를 랭킹(Lv.{LV_MIN} 이상)에서 찾지 못했습니다.")
            continue
        if me not in names:
            picked.append(hit)
        added.append(me)

    save_pool(POOL_FILE, picked)
    print(f"{POOL_FILE}: {len(picked)}명 (레벨 5구간별 인원 비례, 구간 최소 {MIN_PER_BAND}명"
          f"{', 본인 캐릭터 ' + ', '.join(added) + ' 포함' if added else ''})")
    show_dist(picked)


def pool_rows():
    with open(POOL_FILE, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------- 2) 캐릭터별 수집 ----------
class Snap:
    """캐릭터 1명의 상태(state)와 원본 응답(raw)"""

    def __init__(self, world, name):
        self.key = f"{world}_{name}"
        self.sp = f"{DIR}/state/{self.key}.json"
        self.rp = f"{DIR}/raw/{self.key}.json"
        self.st = jload(self.sp, {"world": world, "name": name})
        self.raw = jload(self.rp, {})
        self.last_err = ""

    def save(self):
        jsave(self.rp, self.raw)
        jsave(self.sp, self.st)

    def get(self, kind, path, ds):
        """이미 받은 응답은 다시 부르지 않는다. 실패하면 None (last_err에 이유)."""
        k = f"{kind}|{ds}"
        if k in self.raw:
            return self.raw[k]
        b = call(path, ocid=self.st["ocid"], date=ds)
        if "_err" in b:
            self.last_err = b["_err"]
            if kind in OPTIONAL and is_4xx(self.last_err):
                self.raw[k] = {}                      # 데이터 없음 = 빈 값으로 통과
                return self.raw[k]
            return None
        self.raw[k] = b
        return b


def fail(S, kind):
    """조회 실패 처리: 4xx(데이터 없음)는 최종 탈락, 그 밖의 오류는 다음 실행 때 재시도."""
    if is_4xx(S.last_err):
        S.st.update(status="api_fail", fail_kind=kind, fail_err=S.last_err)
        S.save()
        return "api_fail"
    S.save()
    return "retry"


def process(c):
    S = Snap(c["world"], c["name"])
    st = S.st
    st["mine"] = int(str(c.get("mine", 0)) == "1")
    st["pilot"] = int(str(c.get("pilot", 0)) == "1")

    if st.get("status") in FINAL:
        return "skip"

    # ocid
    if "ocid" not in st:
        r = call("/id", character_name=c["name"])
        if "_err" in r:
            if r["_err"].startswith("400"):
                st["status"] = "bad"
                S.save()
                return "bad"
            return "retry"
        st["ocid"] = r["ocid"]
        S.save()

    # 1) 주간 최대 전투력 날짜 (마지막 날 먼저 보고 너무 낮으면 나머지 생략)
    cps = {}
    for i, ds in enumerate([DAYS[-1]] + DAYS[:-1]):
        b = S.get("stat", "/character/stat", ds)
        if b is None:
            return fail(S, "stat")
        cps[ds] = cp_of(b)
        if i == 0 and cps[ds] < CP_MIN * SCREEN_RATIO:
            st.update(status="screen_fail", cp=cps[ds])
            S.save()
            return "screen_fail"

    best = max(cps, key=cps.get)
    st.update(cp=cps[best], best_date=best)
    if cps[best] < CP_MIN:
        st["status"] = "screen_fail"
        S.save()
        return "screen_fail"

    # 2) 그날 보스 프리셋을 입고 있었는지
    it = S.get("item", "/character/item-equipment", best)
    if it is None:
        return fail(S, "item")
    n, _ = pick_boss(it)
    st.update(boss_preset=n, active_preset=it.get("preset_no"))
    if not n or it.get("preset_no") != n:
        st["status"] = "hunt"
        S.save()
        return "hunt"

    # 3) 방치 부캐 제외: 4주 전보다 레벨·경험치가 올랐는지 (나머지를 부르기 전에 걸러 호출 절약)
    if REQUIRE_ACTIVITY:
        b0 = S.get("basic", "/character/basic", ACT_DATE)
        if b0 is None:
            return fail(S, "basic")
        b1 = S.get("basic", "/character/basic", best)
        if b1 is None:
            return fail(S, "basic")
        p0, p1 = level_progress(b0), level_progress(b1)
        if p0 is not None and p1 is not None and p1 <= p0:
            st["status"] = "inactive"
            S.save()
            return "inactive"

    # 4) 나머지 스펙을 같은 날짜로
    for kind, path in SNAP_ENDPOINTS.items():
        if S.get(kind, path, best) is None:
            return fail(S, kind)

    st["status"] = "done"
    S.save()
    return "done"


def run(limit=None):
    cands = pool_rows()
    if limit:
        mine = [c for c in cands if c.get("mine") == "1"]
        cands = cands[:limit] + [c for c in mine if c not in cands[:limit]]

    cnt, t0 = Counter(), time.time()
    ex = ThreadPoolExecutor(WORKERS)
    futs = {ex.submit(process, c): c for c in cands}

    try:
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                res = f.result()
            except Exception as e:
                res = "error"
                if cnt["error"] < 5:
                    print(f"  ! {c['world']} {c['name']}: {type(e).__name__} {e}", flush=True)
            cnt[res] += 1
            if i % 50 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] {dict(cnt)} ({(time.time() - t0) / 60:.1f}분)", flush=True)
    except KeyboardInterrupt:
        print("\n중단합니다 (같은 명령으로 이어받기 가능)")
        ex.shutdown(wait=False, cancel_futures=True)
        os._exit(0)

    ex.shutdown()
    if cnt["retry"] or cnt["error"]:
        print(f"오류로 건너뛴 캐릭터 {cnt['retry'] + cnt['error']}명 -> 같은 명령을 다시 실행하면 재시도합니다.")


# ---------- 진행 상황 ----------
def load_states():
    d = f"{DIR}/state"
    return [jload(os.path.join(d, p), {}) for p in os.listdir(d) if p.endswith(".json")]


def stats():
    pool = pool_rows() if os.path.exists(POOL_FILE) else []
    states = {f"{st.get('world')}_{st.get('name')}": st for st in load_states()}
    S = [states[f"{c['world']}_{c['name']}"] for c in pool if f"{c['world']}_{c['name']}" in states]
    lv = {f"{c['world']}_{c['name']}": int(c["level"]) for c in pool}

    c = Counter(st.get("status", "대기") for st in S)
    print(f"처리한 후보 {len(S)}명 / 풀 {len(pool)}명")
    for k, v in LABEL.items():
        print(f"  {v}: {c.get(k, 0)}")

    over = sum(c.get(k, 0) for k in ("done", "hunt", "inactive", "api_fail"))
    if over:
        print(f"전투력 기준 통과자 중 최종 완료율 {c.get('done', 0) / over:.1%}")

    # 레벨 구간별: 처리 인원, 완료율, 주된 탈락 사유
    bands = {}
    for st in S:
        if st.get("status") in FINAL:
            bands.setdefault(band_of(lv[f"{st['world']}_{st['name']}"]), []).append(st["status"])
    if bands:
        print("레벨 구간별 (처리 완료된 후보 기준):")
        for k in sorted(bands, reverse=True):
            cc = Counter(bands[k])
            main = ", ".join(f"{LABEL[s_]} {n_}" for s_, n_ in cc.most_common() if s_ != "done")
            print(f"  {k}~{k + 4}: {len(bands[k])}명 중 완료 {cc.get('done', 0)} "
                  f"({cc.get('done', 0) / len(bands[k]):.0%}) · 탈락: {main or '없음'}")

    fk = Counter(st.get("fail_kind") for st in S if st.get("status") == "api_fail")
    if fk:
        print("필수 항목 조회 불가 내역:", dict(fk))

    cps = sorted(st["cp"] for st in S if st.get("status") == "done")
    if cps:
        q = lambda p: cps[min(len(cps) - 1, int(p * len(cps)))] / 1e8
        print(f"완료자 전투력(억): 최소 {cps[0] / 1e8:.2f} · 25% {q(.25):.2f} · "
              f"중앙 {q(.5):.2f} · 75% {q(.75):.2f} · 최대 {cps[-1] / 1e8:.2f}")

    for st in S:
        if st.get("mine"):
            print(f"본인 캐릭터 {st['name']}: {LABEL.get(st.get('status', '대기'), st.get('status'))}")


# ---------- 3) 합치기 ----------
ITEM_COLS = ["item_equipment_slot", "item_equipment_part", "item_name", "starforce",
             "scroll_upgrade", "potential_option_grade", "potential_option_1",
             "potential_option_2", "potential_option_3", "additional_potential_option_grade",
             "additional_potential_option_1", "additional_potential_option_2",
             "additional_potential_option_3", "soul_name", "soul_option", "special_ring_level"]
ITEM_JSON = ["item_total_option", "item_base_option", "item_add_option", "item_etc_option",
             "item_starforce_option", "item_exceptional_option"]


def symbol_sums(b):
    arc = aut = 0
    for s in (b or {}).get("symbol", []):
        nm = (s.get("symbol_name") or "").replace(" ", "")
        lv = _int(s.get("symbol_level"))
        if "아케인" in nm:
            arc += lv
        elif "어센틱" in nm and "그랜드" not in nm:
            aut += lv
    return arc, aut


def build():
    chars, items = [], []

    keys = {(r["world"], r["name"]) for r in pool_rows()}
    for st in load_states():
        if st.get("status") != "done" or (st.get("world"), st.get("name")) not in keys:
            continue
        S = Snap(st["world"], st["name"])
        d = st["best_date"]
        g = lambda k: S.raw.get(f"{k}|{d}") or {}

        it, n = g("item"), st["boss_preset"]
        boss_items = it.get(f"item_equipment_preset_{n}") or []
        m = item_metrics(boss_items)
        stat, basic, union, champ = parse_stat(g("stat")), g("basic"), g("union"), g("union_champion")
        hexa = g("hexa").get("character_hexa_core_equipment", [])
        arc, aut = symbol_sums(g("symbol"))
        champs = champ.get("union_champion") or []

        row = {"world": st["world"], "name": st["name"], "ocid": st["ocid"], "mine": st.get("mine", 0),
               "pilot": st.get("pilot", 0),
               "date": d, "level": basic.get("character_level"),
               "exp_rate": basic.get("character_exp_rate"),
               "image": basic.get("character_image"), "boss_preset": n}
        row.update({k: stat.get(k, "") for k in STAT_KEYS})
        row.update({k: m[k] for k in ("starforce_sum", "pot_score", "add_pot_score")})
        row.update({f"hexa_{t}": sum(_int(c.get("hexa_core_level")) for c in hexa
                                     if c.get("hexa_core_type") == t) for t in HEXA_TYPES})
        row.update(arcane_sum=arc, authentic_sum=aut,
                   union_level=union.get("union_level"),
                   artifact_level=union.get("union_artifact_level"),
                   champion_count=len(champs),
                   champion_grade_sum=sum(CHAMP_GRADE.get(c.get("champion_grade"), 0) for c in champs),
                   sets=json.dumps({s.get("set_name"): s.get("total_set_count")
                                    for s in g("setfx").get("set_effect", [])}, ensure_ascii=False))
        chars.append(row)

        for x in boss_items:
            r = {"world": st["world"], "name": st["name"]}
            r.update({k: x.get(k, "") for k in ITEM_COLS})
            r.update({k: json.dumps(x.get(k) or {}, ensure_ascii=False) for k in ITEM_JSON})
            items.append(r)

    if not chars:
        print("완료된 캐릭터가 없습니다.")
        return

    for path, rows in ((f"{OUT}_chars.csv", chars), (f"{OUT}_items.csv", items)):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), restval="")
            w.writeheader()
            w.writerows(rows)

    print(f"{OUT}_chars.csv: {len(chars)}명 (시험 수집과 겹침 {sum(r['pilot'] for r in chars)}명) / "
          f"{OUT}_items.csv: {len(items)}행 "
          f"(1명당 평균 {len(items) / len(chars):.1f}부위)")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "pool":
        make_pool()
    elif cmd == "run":
        run(int(a[1]) if len(a) > 1 else None)
    elif cmd == "stats":
        stats()
    elif cmd == "build":
        build()
    else:
        print(__doc__)
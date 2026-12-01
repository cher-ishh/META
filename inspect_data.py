"""
META 데이터 점검 (API 호출 없음, collect.py에 설정된 폴더(DIR)의 원본만 읽음)
  python inspect_data.py        # 화면 출력 + inspect_report.txt 저장

collect.py, config.py와 같은 폴더에서 실행한다.
2만 명 수집 전에 "이 기준과 항목으로 돌려도 되는가"를 확인하는 용도.
"""
import os
import re
import sys
from collections import Counter

import collect as C

OUT = open("inspect_report.txt", "w", encoding="utf-8")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")


def head(t):
    p("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def pct(a, b):
    return f"{a / b:.1%}" if b else "-"


def quant(v):
    v = sorted(v)
    if not v:
        return "-"
    q = lambda x: v[min(len(v) - 1, int(x * len(v)))]
    return f"최소 {v[0]:.3g} · 10% {q(.1):.3g} · 중앙 {q(.5):.3g} · 90% {q(.9):.3g} · 최대 {v[-1]:.3g}"


# ---------- 불러오기 ----------
pool = C.pool_rows()
lv = {f"{r['world']}_{r['name']}": int(r["level"]) for r in pool}
states = {f"{st.get('world')}_{st.get('name')}": st for st in C.load_states()}
S = [states[k] for k in lv if k in states]
done = [st for st in S if st.get("status") == "done"]


def raw_of(st):
    return C.jload(f"{C.DIR}/raw/{st['world']}_{st['name']}.json", {})


def g(raw, st, kind):
    return raw.get(f"{kind}|{st.get('best_date')}") or {}


def boss_items(raw, st):
    n = st.get("boss_preset")
    return g(raw, st, "item").get(f"item_equipment_preset_{n}") or [] if n else []


RAWS = {f"{st['world']}_{st['name']}": raw_of(st) for st in done}
p(f"풀 {len(pool)}명 · 처리 {len(S)}명 · 완료 {len(done)}명")
if not done:
    p("완료된 캐릭터가 없습니다.")
    sys.exit()


# ---------- A. 필터 ----------
head("A-1. 단계별·레벨 구간별 결과")
c = Counter(st.get("status", "대기") for st in S)
for k, v in C.LABEL.items():
    p(f"  {v}: {c.get(k, 0)} ({pct(c.get(k, 0), len(S))})")
bands = {}
for st in S:
    if st.get("status") in C.FINAL:
        bands.setdefault(C.band_of(lv[f"{st['world']}_{st['name']}"]), Counter())[st["status"]] += 1
for k in sorted(bands, reverse=True):
    cc, n = bands[k], sum(bands[k].values())
    p(f"  {k}~{k + 4}: {n}명 · " + " · ".join(f"{C.LABEL[s]} {pct(v, n)}" for s, v in cc.most_common()))

head("A-2. 보스 프리셋 판별 확인")
drop_left = [st for st in done if C.item_metrics(boss_items(RAWS[f"{st['world']}_{st['name']}"], st))["drop_sum"] > 0]
p(f"  보스 프리셋에 드롭률 옵션이 남아 있는 완료자: {len(drop_left)}명 ({pct(len(drop_left), len(done))})")
for st in drop_left[:5]:
    p(f"    예: {st['world']} {st['name']}")
npre = Counter(sum(1 for n in (1, 2, 3) if g(RAWS[f"{st['world']}_{st['name']}"], st, "item")
                   .get(f"item_equipment_preset_{n}")) for st in done)
p(f"  장비 프리셋을 몇 개 쓰나: {dict(sorted(npre.items()))}")
gap = []
for st in done:
    raw = RAWS[f"{st['world']}_{st['name']}"]
    last = C.cp_of(raw.get(f"stat|{C.DAYS[-1]}"))
    if st.get("cp") and last:
        gap.append(1 - last / st["cp"])
p(f"  마지막 날 전투력이 주간 최고보다 낮은 비율(1 - 마지막/최고): {quant(gap)}")
p(f"  최고 전투력 날짜 분포: {dict(sorted(Counter(st.get('best_date') for st in done).items()))}")


# ---------- B. 본인 캐릭터 ----------
head("B. 본인 캐릭터 (게임 화면과 대조용)")
for me in C.MY_CHARS:
    st = next((x for x in states.values() if x.get("name") == me), None)
    if not st:
        p(f"  {me}: 아직 처리되지 않았습니다.")
        continue
    p(f"  {me}: 상태 {C.LABEL.get(st.get('status', '대기'), st.get('status'))} · "
      f"전투력 {st.get('cp', '-')} · 기준 날짜 {st.get('best_date', '-')} · "
      f"보스 프리셋 {st.get('boss_preset', '-')} (착용 중 {st.get('active_preset', '-')})")
    raw = raw_of(st)
    for x in boss_items(raw, st):
        pot = " / ".join(v for v in (x.get(f"potential_option_{i}") for i in (1, 2, 3)) if v)
        add = " / ".join(v for v in (x.get(f"additional_potential_option_{i}") for i in (1, 2, 3)) if v)
        p(f"    [{x.get('item_equipment_slot')}] {x.get('item_name')} · {x.get('starforce')}성 · "
          f"잠재 {x.get('potential_option_grade') or '-'}: {pot or '-'} · "
          f"에디 {x.get('additional_potential_option_grade') or '-'}: {add or '-'}")
    hexa = g(raw, st, "hexa").get("character_hexa_core_equipment", [])
    p("    헥사: " + ", ".join(f"{h.get('hexa_core_name')} {h.get('hexa_core_level')}" for h in hexa))
    sym = g(raw, st, "symbol").get("symbol", [])
    p("    심볼: " + ", ".join(f"{s.get('symbol_name')} {s.get('symbol_level')}" for s in sym))
    u = g(raw, st, "union")
    p(f"    유니온 레벨 {u.get('union_level')} · 아티팩트 레벨 {u.get('union_artifact_level')}")
    ch = g(raw, st, "union_champion").get("union_champion") or []
    p("    유니온 챔피언: " + (", ".join(f"{x.get('champion_class') or x.get('champion_name')} "
                                   f"{x.get('champion_grade')}" for x in ch) or "없음"))


# ---------- C. 장비 ----------
head("C. 장비 부위")
slots, per = Counter(), []
for st in done:
    its = boss_items(RAWS[f"{st['world']}_{st['name']}"], st)
    per.append(len(its))
    slots.update(x.get("item_equipment_slot") for x in its)
p(f"  1명당 부위 수: {dict(sorted(Counter(per).items()))}")
p("  부위별 장착 비율 (비율이 낮은 부위 = 빈 칸이 많음):")
for s, v in slots.most_common():
    p(f"    {s}: {pct(v, len(done))}")


# ---------- D. 이벤트 장비 ----------
head("D. 이벤트 장비")
CH_SLOTS = ["모자", "상의", "하의", "어깨장식", "장갑", "신발", "망토"]
ch_slot, ch_n, ch_by_band = Counter(), [], {}
dom = Counter()
rings = Counter()
for st in done:
    its = boss_items(RAWS[f"{st['world']}_{st['name']}"], st)
    n = 0
    for x in its:
        nm, sl = x.get("item_name") or "", x.get("item_equipment_slot") or ""
        if "도전자" in nm:
            ch_slot[sl] += 1
            n += 1
        if "도미네이터" in nm:
            dom[(bool(x.get("additional_potential_option_grade")), C._int(x.get("starforce")) == 15)] += 1
        if sl.startswith("반지"):
            rings[nm] += 1
    ch_n.append(n)
    ch_by_band.setdefault(int(st["cp"] // 50_000_000) * 5, []).append(n)
p(f"  도전자 장비를 1개 이상 입은 완료자: {pct(sum(1 for n in ch_n if n), len(done))}")
p(f"  1명당 도전자 부위 수: {dict(sorted(Counter(ch_n).items()))}")
p("  부위별 도전자 착용 비율:")
for s, v in ch_slot.most_common():
    p(f"    {s}: {pct(v, len(done))}")
p("  전투력 구간별 평균 도전자 부위 수:")
for k in sorted(ch_by_band):
    v = ch_by_band[k]
    p(f"    {k / 10:.1f}억~{(k + 5) / 10:.1f}억: {len(v)}명 · 평균 {sum(v) / len(v):.2f}부위")
p("  도미네이터 펜던트 (에디셔널 있음, 15성):")
for (has_add, sf15), v in sorted(dom.items()):
    tag = " <- 이벤트 도미로 추정" if not has_add and sf15 else ""
    p(f"    에디 {'있음' if has_add else '없음'} · {'15성' if sf15 else '15성 아님'}: {v}개{tag}")
p("  많이 끼는 반지 상위 10:")
for nm, v in rings.most_common(10):
    p(f"    {nm}: {v}")


# ---------- E. 잠재 문구 ----------
head("E. 잠재·에디셔널 문구")
lines, tmpl = Counter(), Counter()
for st in done:
    for x in boss_items(RAWS[f"{st['world']}_{st['name']}"], st):
        for pre in ("potential_option_", "additional_potential_option_"):
            for i in (1, 2, 3):
                v = x.get(f"{pre}{i}")
                if v:
                    lines[v] += 1
                    tmpl[re.sub(r"\d+", "#", v)] += 1
tot = sum(lines.values())
p(f"  전체 줄 수 {tot} · 서로 다른 문구 {len(lines)}개 · 숫자를 #으로 바꾼 옵션 종류 {len(tmpl)}개")
top = sum(v for _, v in tmpl.most_common(50))
p(f"  옵션 종류 상위 50개가 전체의 {pct(top, tot)}")
p("  옵션 종류 상위 50:")
for t, v in tmpl.most_common(50):
    p(f"    {v:6d}  {t}")


# ---------- F. 그 밖의 항목 ----------
head("F. 그 밖의 항목")
hx_names, hx_n, sym_names, sym_n = Counter(), [], Counter(), []
for st in done:
    raw = RAWS[f"{st['world']}_{st['name']}"]
    hx = g(raw, st, "hexa").get("character_hexa_core_equipment", [])
    hx_n.append(len(hx))
    hx_names.update(f"{h.get('hexa_core_type')} | {h.get('hexa_core_name')}" for h in hx)
    sy = g(raw, st, "symbol").get("symbol", [])
    sym_n.append(len(sy))
    sym_names.update(s.get("symbol_name") for s in sy)
p(f"  헥사 코어 수: {dict(sorted(Counter(hx_n).items()))}")
p("  헥사 코어 (종류 | 이름: 가진 비율):")
for k, v in hx_names.most_common():
    p(f"    {k}: {pct(v, len(done))}")
p(f"  심볼 수: {dict(sorted(Counter(sym_n).items()))}")
for k, v in sym_names.most_common():
    p(f"    {k}: {pct(v, len(done))}")

p("\n  응답 구조 (완료자 1명 예시의 최상위 키) — 사용 중 프리셋 표시가 있는지 확인:")
ex = done[0]
raw = RAWS[f"{ex['world']}_{ex['name']}"]
for kind in ("hyper", "ability", "hexa_stat", "union_raider", "union_artifact", "union_champion", "setfx"):
    b = g(raw, ex, kind)
    keys = list(b)
    hint = [k for k in keys if "preset" in k or "use" in k]
    p(f"    {kind}: {keys}" + (f"  <- 프리셋 관련: {hint}" if hint else ""))

p("\n  항목별 빈 응답 비율 (완료자 기준):")
for kind in ["stat", "item"] + list(C.SNAP_ENDPOINTS):
    empty = sum(1 for st in done if not g(RAWS[f"{st['world']}_{st['name']}"], st, kind))
    p(f"    {kind}: {pct(empty, len(done))}")
champ_empty = sum(1 for st in done
                  if not g(RAWS[f"{st['world']}_{st['name']}"], st, "union_champion").get("union_champion"))
p(f"  유니온 챔피언이 없는 완료자: {pct(champ_empty, len(done))}")

OUT.close()
print("\n-> inspect_report.txt 저장")
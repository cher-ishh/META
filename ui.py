"""META 시연 앱 화면 조각 (HTML/CSS). app.py가 불러 쓴다. 계산은 하지 않고 그리기만 한다."""
import html

PINK, PINK_D, PINK_L = "#F4A3B0", "#D45A78", "#FDE7EB"
MINT, MINT_D, MINT_L = "#8ED1CC", "#2A8F87", "#E3F5F3"
INK, SUB, LINE, BG = "#333333", "#767676", "#E6E6E6", "#F7F7F8"
AVATAR_ZOOM = 250   # 캐릭터 확대 (원 지름 대비 %). 클수록 큼
AVATAR_UP = 25      # 캐릭터를 위로 올리는 정도 (px). 아직 아래면 키우고, 너무 올라가면 줄이기

CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}
.meta-hero {{ display:flex; align-items:flex-end; justify-content:space-between; margin-bottom:6px; }}
.meta-hero h1 {{ font-size:44px; margin:0; color:{INK}; letter-spacing:1px; }}
.meta-hero h1 span {{ color:{PINK_D}; }}
.meta-hero p {{ margin:0; color:{SUB}; font-size:15px; }}
.meta-card {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:18px; padding:22px 26px; }}
.meta-char {{ display:flex; gap:28px; align-items:center; }}
.meta-avatar {{ width:190px; height:190px; border-radius:50%; background-color:{PINK_L}; border:3px solid {PINK};
  flex-shrink:0; overflow:hidden; background-repeat:no-repeat; image-rendering:pixelated; }}
.meta-world {{ display:inline-block; background:{INK}; color:#FFF; border-radius:20px; padding:3px 12px; font-size:13px; margin-right:6px; }}
.meta-tag {{ display:inline-block; background:{BG}; color:{INK}; border-radius:20px; padding:3px 12px; font-size:13px; margin-right:6px; }}
.meta-name {{ font-size:38px; font-weight:800; color:{INK}; margin:8px 0 2px; }}
.meta-lv {{ font-size:18px; color:{INK}; font-weight:700; }}
.meta-bar {{ height:14px; background:{BG}; border-radius:8px; overflow:hidden; position:relative; }}
.meta-bar > div {{ height:100%; border-radius:8px; }}
.meta-cp {{ text-align:right; flex-shrink:0; }}
.meta-cp .v {{ font-size:40px; font-weight:800; color:{PINK_D}; line-height:1.1; }}
.meta-cp .l {{ font-size:13px; color:{SUB}; }}
.meta-rankpill {{ display:inline-block; margin-top:8px; background:{PINK_L}; color:{PINK_D}; font-weight:700; border-radius:20px; padding:4px 14px; font-size:14px; }}
.meta-grid4 {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; }}
.meta-spec .t {{ font-size:14px; color:{SUB}; }}
.meta-spec .v {{ font-size:30px; font-weight:800; color:{INK}; margin:2px 0 10px; }}
.meta-spec .v small {{ font-size:14px; color:{SUB}; font-weight:400; margin-left:4px; }}
.meta-spec .row {{ display:flex; align-items:center; gap:8px; font-size:12px; color:{SUB}; margin-top:6px; }}
.meta-spec .row .meta-bar {{ flex:1; height:9px; }}
.meta-badge {{ font-size:12px; font-weight:700; border-radius:10px; padding:2px 8px; }}
.meta-sec {{ font-size:22px; font-weight:800; color:{INK}; margin:26px 0 4px; }}
.meta-sec small {{ font-size:14px; color:{SUB}; font-weight:400; margin-left:8px; }}
.meta-weak {{ display:grid; grid-template-columns:repeat(5, 1fr); gap:12px; }}
.meta-wk {{ border-radius:16px; padding:16px 16px 14px; background:#FFFFFF; border:1px solid {LINE}; position:relative; }}
.meta-wk.top {{ border:2px solid {PINK}; background:linear-gradient(180deg, {PINK_L} 0%, #FFFFFF 60%); }}
.meta-wk .rk {{ width:30px; height:30px; border-radius:50%; background:{INK}; color:#FFF; font-weight:800; display:flex; align-items:center; justify-content:center; font-size:15px; }}
.meta-wk.top .rk {{ background:{PINK_D}; }}
.meta-wk .slot {{ font-size:22px; font-weight:800; color:{INK}; margin-top:10px; }}
.meta-wk .item {{ font-size:13px; color:{SUB}; min-height:34px; }}
.meta-wk .cmp {{ font-size:12px; color:{SUB}; margin-top:8px; }}
.meta-wk .cmp b {{ color:{INK}; font-size:15px; }}
.meta-wk .sc {{ position:absolute; right:14px; top:16px; font-size:12px; color:{PINK_D}; font-weight:700; }}
.meta-equip {{ display:grid; grid-template-columns:repeat(5, 1fr); gap:8px; }}
.meta-slot {{ height:58px; border-radius:12px; display:flex; flex-direction:column; align-items:center; justify-content:center;
  font-size:13px; color:{INK}; border:1px solid {LINE}; position:relative; }}
.meta-slot b {{ font-size:11px; font-weight:400; color:{SUB}; margin-top:2px; }}
.meta-slot.hot {{ border:2px solid {PINK_D}; font-weight:800; }}
.meta-slot .r {{ position:absolute; left:6px; top:4px; font-size:11px; font-weight:800; color:{PINK_D}; }}
.meta-chips {{ display:flex; flex-wrap:wrap; gap:6px; }}
.meta-chip {{ border-radius:10px; padding:6px 10px; font-size:12px; border:1px solid {LINE}; color:{INK}; }}
.meta-chip.hot {{ border:2px solid {PINK_D}; font-weight:800; }}
.meta-legend {{ display:flex; align-items:center; gap:8px; font-size:12px; color:{SUB}; margin-top:8px; }}
.meta-legend .g {{ width:140px; height:10px; border-radius:6px; background:linear-gradient(90deg, #FFFFFF, {PINK}, {PINK_D}); border:1px solid {LINE}; }}
.meta-foot {{ font-size:12px; color:{SUB}; margin-top:18px; text-align:right; }}
.meta-step {{ display:flex; gap:10px; align-items:center; font-size:15px; color:{INK}; margin:4px 0; }}
.meta-step .d {{ width:22px; height:22px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:12px; font-weight:800; color:#FFF; }}
</style>
"""


def e(s):
    return html.escape(str(s))


def bar(pct, color, height=14):
    pct = max(0.0, min(100.0, float(pct)))
    return (f'<div class="meta-bar" style="height:{height}px"><div style="width:{pct:.1f}%; '
            f'background:{color};"></div></div>')


def hero():
    return ('<div class="meta-hero"><div><h1>ME<span>T</span>A</h1>'
            '<p>MapleStory Evolution &amp; Trend Analysis · 비슷한 캐릭터와 비교해 부족한 부위를 찾아 드려요</p></div>'
            '<p>레테 8,873명으로 학습한 마스킹 오토인코더</p></div>')


def steps_html(steps, cur):
    """steps: 단계 이름 목록, cur: 지금 진행 중인 단계 번호(0부터). cur 이전은 완료."""
    out = []
    for i, s in enumerate(steps):
        if i < cur:
            d = f'<div class="d" style="background:{MINT_D}">✓</div>'
            st = ""
        elif i == cur:
            d = f'<div class="d" style="background:{PINK_D}">{i + 1}</div>'
            st = "font-weight:800;"
        else:
            d = f'<div class="d" style="background:#C8C8C8">{i + 1}</div>'
            st = f"color:{SUB};"
        out.append(f'<div class="meta-step" style="{st}">{d}<span>{e(s)}</span></div>')
    return "".join(out)


def char_card(info):
    """info: name, world, job, guild, level, exp_rate(float %), image, cp(int), cp_top(float %), n_ref(int)"""
    av = (f'background-image:url({e(info["image"])}); '
          f'background-size:{AVATAR_ZOOM}%; background-position:50% calc(50% - {AVATAR_UP}px);') if info.get("image") else ""
    guild = f'<span class="meta-tag">길드 {e(info["guild"])}</span>' if info.get("guild") else ""
    exp = float(info.get("exp_rate") or 0)
    cp = int(info.get("cp") or 0)
    eok, man = cp // 100_000_000, (cp % 100_000_000) // 10_000
    cp_txt = f"{eok}억 {man:,}만" if eok else f"{man:,}만"
    return (
        '<div class="meta-card meta-char">'
        f'<div class="meta-avatar" style="{av}"></div>'
        '<div style="flex:1; min-width:0;">'
        f'<span class="meta-world">{e(info["world"])}</span><span class="meta-tag">{e(info["job"])}</span>{guild}'
        f'<div class="meta-name">{e(info["name"])}</div>'
        f'<div style="display:flex; align-items:baseline; gap:12px; margin-bottom:6px;">'
        f'<span class="meta-lv">Lv. {e(info["level"])}</span>'
        f'<span style="font-size:14px; color:{SUB};">경험치 {exp:.3f}%</span></div>'
        f'{bar(exp, f"linear-gradient(90deg, {PINK}, {PINK_D})")}'
        f'<div style="display:flex; justify-content:space-between; font-size:12px; color:{SUB}; margin-top:4px;">'
        f'<span>Lv. {e(info["level"])}</span><span>Lv. {int(info["level"]) + 1}</span></div>'
        '</div>'
        '<div class="meta-cp">'
        f'<div class="l">전투력</div><div class="v">{cp_txt}</div>'
        f'<div class="meta-rankpill">레테 {info.get("n_ref", 0):,}명 중 상위 {info.get("cp_top", 0):.1f}%</div>'
        '</div></div>'
    )


def spec_cards(cards):
    """cards: [{title, mine, ref, unit}] ref = 비슷한 캐릭터 평균"""
    out = []
    for c in cards:
        mine, ref = float(c["mine"]), float(c["ref"])
        scale = max(mine, ref, 1e-9) * 1.15
        diff = mine - ref
        good = diff >= 0
        badge = (f'<span class="meta-badge" style="background:{MINT_L if good else PINK_L}; '
                 f'color:{MINT_D if good else PINK_D};">{"+" if good else ""}{diff:,.1f}</span>')
        out.append(
            '<div class="meta-card meta-spec">'
            f'<div class="t">{e(c["title"])}</div>'
            f'<div class="v">{mine:,.{c.get("dp", 0)}f}<small>{e(c.get("unit", ""))}</small> {badge}</div>'
            f'<div class="row"><span style="width:42px;">나</span>{bar(mine / scale * 100, PINK_D, 9)}</div>'
            f'<div class="row"><span style="width:42px;">비슷한</span>{bar(ref / scale * 100, "#BDBDBD", 9)}'
            f'<span>{ref:,.{c.get("dp", 0)}f}</span></div>'
            '</div>')
    return '<div class="meta-grid4">' + "".join(out) + "</div>"


def weak_cards(rows):
    """rows: [{rank, slot, item, expected, actual, score}] (최대 5개)"""
    out = []
    for r in rows:
        top = " top" if r["rank"] <= 3 else ""
        out.append(
            f'<div class="meta-wk{top}">'
            f'<div class="rk">{r["rank"]}</div><div class="sc">부족 점수 {r["score"]:.2f}</div>'
            f'<div class="slot">{e(r["slot"])}</div>'
            f'<div class="item">{e(r["item"])}</div>'
            f'<div class="cmp">기대값 <b>{r["expected"]:g}</b></div>'
            f'{bar(r["exp_pct"], "#BDBDBD", 8)}'
            f'<div class="cmp">내 값 <b style="color:{PINK_D}">{r["actual"]:g}</b></div>'
            f'{bar(r["act_pct"], PINK_D, 8)}'
            '</div>')
    return '<div class="meta-weak">' + "".join(out) + "</div>"


def _heat(v, vmax):
    """0 -> 흰색, vmax -> 진한 분홍"""
    t = 0.0 if vmax <= 0 else max(0.0, min(1.0, v / vmax))
    a = (255, 255, 255)
    b = (0xF4, 0xA3, 0xB0) if t < 0.6 else (0xD4, 0x5A, 0x78)
    tt = t / 0.6 if t < 0.6 else (t - 0.6) / 0.4
    a = a if t < 0.6 else (0xF4, 0xA3, 0xB0)
    c = tuple(int(a[i] + (b[i] - a[i]) * tt) for i in range(3))
    return "#%02X%02X%02X" % c


def equip_map(slots, scores, top_rank, vmax):
    """slots: 장비 25칸 이름(게임 장비창 순서), scores: {칸 이름: 점수}, top_rank: {칸 이름: 순위}"""
    out = []
    for s in slots:
        v = scores.get(s, 0.0)
        rk = top_rank.get(s)
        cls = " hot" if rk else ""
        r = f'<span class="r">{rk}</span>' if rk else ""
        dark = vmax > 0 and v / vmax > 0.6
        fg = "color:#FFFFFF;" if dark else ""
        sub = ' style="color:#FFFFFF;"' if dark else ""
        rr = f'<span class="r" style="color:#FFFFFF;">{rk}</span>' if (rk and dark) else r
        out.append(f'<div class="meta-slot{cls}" style="background:{_heat(v, vmax)}; {fg}">{rr}{e(s)}<b{sub}>{v:.2f}</b></div>')
    return '<div class="meta-equip">' + "".join(out) + "</div>"


def chip_map(items, top_rank, vmax):
    """items: [(칸 이름, 점수)]"""
    out = []
    for name, v in items:
        rk = top_rank.get(name)
        cls = " hot" if rk else ""
        pre = f"{rk}위 · " if rk else ""
        out.append(f'<div class="meta-chip{cls}" style="background:{_heat(v, vmax)};">{pre}{e(name)} '
                   f'<span style="color:{SUB};">{v:.2f}</span></div>')
    return '<div class="meta-chips">' + "".join(out) + "</div>"


def legend():
    return ('<div class="meta-legend"><span>부족 점수 낮음</span><div class="g"></div><span>높음</span>'
            '<span style="margin-left:12px;">숫자 = 부족 순위</span></div>')
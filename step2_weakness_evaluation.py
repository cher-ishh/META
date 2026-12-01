"""
2단계: 평가 장치 (약점 만들기 + 채점 도구)

  python step2_weakness_evaluation.py
  (step1_data.npz 와 같은 폴더에서 실행)

왜 필요한가
  실제 데이터에는 '어디가 부족한지' 정답이 없다. 그래서 캐릭터의 한 칸을 일부러 낮춰 정답을 아는 시험지를 만들고,
  모델이 그 칸을 상위에 짚는지 채점한다. 모델보다 먼저 만들어 시험 방식을 고정한다 (결과를 보고 평가를 고르지 않기 위해).

하는 일
  ① 약점 만들기: 같은 전투력대 학습 캐릭터 중 하위 10%(명확) / 30%(미묘)에 해당하는 '실제 값'이나 '실제 아이템'으로 바꾼다.
     원래보다 나빠질 때만 약점으로 인정한다. 약점 종류(7종)를 같은 확률로 고른 뒤 칸을 고른다.
     시험지 3개(1개·명확 / 1개·미묘 / 2~3개·명확)를 검증 캐릭터와 테스트 캐릭터 모두에 대해 지금 만들어 저장한다.
     -> 네 모델이 똑같은 시험지로 평가받는다. 테스트 시험지는 마지막에 한 번만 쓴다.
  ② 채점 도구 (3·4단계 코드가 이 파일을 불러서 쓴다)
     - 부족한 점 점수: 칸을 가리고 구한 기대값과 실제값의 차이 / 평소 오차, 칸 안 특징 중 최댓값
     - 채점: 약점 k개 -> (k+2)위 안이면 짚음 (k=1이면 3위), 1위 비율, 순위 상승
  ③ 장치 점검: '모든 값이 평균이어야 한다'고 보는 가장 단순한 기준으로 돌려 본다 (비교 모델이 아니라 점검용)

결과
  step2_weakness.npz   시험지 (검증용 3개 + 테스트용 3개)
  step2_report.txt     약점 개수, 예시, 장치 점검 결과
"""
from collections import Counter

import numpy as np

# ---------------- 설정 (결과를 보기 전에 정한 값) ----------------
STEP1 = "step1_data.npz"
OUT = "step2_weakness.npz"
SEED = 0
CP_EDGES = [1e8, 1.5e8, 2e8, 2.5e8]          # 전투력대 5개: 0.5~1억 / 1~1.5억 / 1.5~2억 / 2~2.5억 / 2.5억+
CONDITIONS = [("1개·명확", 0.10, 1, 1),        # (이름, 하위 몇 %, 약점 개수 최소, 최대)
              ("1개·미묘", 0.30, 1, 1),
              ("2~3개·명확", 0.10, 2, 3)]
MIN_REF = 30            # 같은 전투력대 비교 대상이 이보다 적으면 전체 학습 데이터로 대신
EVENT_SLOT_MIN = 0.05   # 학습 데이터에서 이벤트 장비 비율이 5% 이상인 부위만 ③ 대상
S_FLOOR = 0.05          # 평소 오차의 하한 (표준화 단위). 거의 안 틀리는 특징에서 점수가 폭주하지 않게
NEUTRAL = {"하이퍼_LUK", "하이퍼_상태 이상 내성", "하이퍼_일반 몬스터 공격 시 데미지 증가",
           "하이퍼_획득 경험치", "하이퍼_아케인포스"}      # 많다고 좋은 게 아님 -> 점수에서만 뺀다 (입력에는 사용)

TYPES = ["스타포스", "잠재·에디 옵션", "이벤트 장비", "헥사", "심볼", "유니온 레벨", "유니온 챔피언"]
SLOTS = ["무기", "보조무기", "엠블렘", "모자", "상의", "하의", "어깨장식", "장갑", "신발", "망토",
         "벨트", "얼굴장식", "눈장식", "귀고리", "펜던트", "펜던트2", "반지1", "반지2", "반지3", "반지4",
         "예비 특수 반지", "포켓 아이템", "기계 심장", "훈장", "뱃지"]
POT_KEYS = ["INT%", "올스탯%", "마력%", "보공%", "방무%", "데미지%", "크뎀%", "쿨감초", "레벨당INT"]   # preprocess.py와 같음
ADD_KEYS = ["INT%", "마력", "마력%", "INT", "올스탯%", "크확%", "레벨당INT", "공격력"]


# ---------------- 1단계 데이터 읽기 ----------------
class Step1:
    def __init__(self, path=STEP1):
        d = np.load(path)
        for k in d.files:
            setattr(self, k, d[k])
        self.raw = self.raw.astype(np.float64)
        self.X = self.X.astype(np.float64)
        self.raw_ci = {c: i for i, c in enumerate(self.raw_cols)}
        self.G = len(self.group_names)
        self.gidx = [np.where(self.feat_group == g)[0] for g in range(self.G)]
        self.gid = {n: g for g, n in enumerate(self.group_names)}
        self.band = np.digitize(self.cp, CP_EDGES)
        # 점수 방향: +1 많을수록 좋음 / -1 많을수록 나쁨(이벤트 장비, 무의미 줄) / 0 점수에서 제외
        self.sign = np.array([-1.0 if (c.endswith("|이벤트장비") or c.endswith("_무의미줄"))
                              else (0.0 if c in NEUTRAL else 1.0) for c in self.cols])

    def rows(self, which):
        """학습/검증/테스트 캐릭터 번호. 본인 캐릭터는 평가에서 빼고 사례로만 쓴다"""
        return np.where((self.split == which) & (self.mine == 0))[0]

    def standardize(self, raw):
        """원래 값(특징 863개) -> 모델 입력(482개, 1단계와 같은 기준)"""
        return (raw[:, self.keep_idx] - self.mean) / self.std


# ---------------- ① 약점 만들기 ----------------
class Weakener:
    def __init__(self, D):
        self.D = D
        R, ci = D.raw, D.raw_ci
        self.tr = D.rows("train")
        kept = set(D.cols.tolist())
        self.worn = {s: R[:, ci[f"{s}|착용"]] == 1 for s in SLOTS}
        self.event = {s: R[:, ci[f"{s}|이벤트장비"]] == 1 for s in SLOTS}
        self.sf_slots = [s for s in SLOTS if f"{s}|스타포스" in kept]
        self.event_slots = [s for s in SLOTS if self.event[s][self.tr].mean() >= EVENT_SLOT_MIN]
        # 잠재·에디 '유효 옵션 품질' = 유효 옵션 값을 옵션별 표준편차로 나눠 더한 값 (종류가 달라도 같은 눈금)
        self.tier = {}
        for s in SLOTS:
            for t, keys in (("잠재", POT_KEYS), ("에디", ADD_KEYS)):
                valid = [ci[f"{s}|{t}_{k}"] for k in keys]
                sc = R[self.tr][:, valid].std(0)
                use = sc > 0
                qual = (R[:, valid][:, use] / sc[use]).sum(1) if use.any() else np.zeros(len(R))
                self.tier[(s, t)] = dict(valid=valid, junk=ci[f"{s}|{t}_무의미줄"], grade=ci[f"{s}|{t}등급"], qual=qual)
        self.single = [(g, k) for g, k in enumerate(D.group_kinds) if k in ("hexa", "symbol", "union_level")]
        self.champ = D.gid.get("유니온 챔피언")
        self._cache = {}

    def _ref(self, key, band, mask_fn):
        """같은 전투력대 학습 캐릭터 중 조건에 맞는 사람 (적으면 전체 학습 데이터)"""
        if (key, band) not in self._cache:
            m = mask_fn()
            ref = self.tr[(self.D.band[self.tr] == band) & m[self.tr]]
            if len(ref) < MIN_REF:
                ref = self.tr[m[self.tr]]
            self._cache[(key, band)] = ref
        return self._cache[(key, band)]

    @staticmethod
    def _at(ref, vals, q):
        """기준값이 하위 q 위치인 실제 캐릭터"""
        return ref[np.argsort(vals, kind="stable")[int(q * (len(ref) - 1))]]

    def candidates(self, r, q, rng):
        """캐릭터 r에 만들 수 있는 약점: {종류: [(칸 번호, {원래 열 번호: 새 값})]}"""
        D, R, b = self.D, self.D.raw, self.D.band[r]
        ci = D.raw_ci
        out = {t: [] for t in TYPES}
        normal = lambda s: self.worn[s][r] and not self.event[s][r]
        allrows = lambda: np.ones(len(R), bool)

        for s in self.sf_slots:                                            # ① 스타포스
            c = ci[f"{s}|스타포스"]
            if normal(s) and R[r, c] > 0:
                ref = self._ref(("sf", s), b, lambda: self.worn[s] & ~self.event[s])
                donor = self._at(ref, R[ref, c], q)
                if R[donor, c] < R[r, c]:
                    out["스타포스"].append((D.gid[f"장비:{s}"], {c: R[donor, c]}))

        for (s, t), tv in self.tier.items():                               # ② 잠재·에디 옵션
            if not normal(s) or tv["qual"][r] <= 0:
                continue
            g = R[r, tv["grade"]]
            ref = self._ref(("tier", s, t, g), b,
                            lambda: self.worn[s] & ~self.event[s] & (R[:, tv["grade"]] == g))
            if len(ref) < MIN_REF:
                continue
            donor = self._at(ref, tv["qual"][ref], q)
            if tv["qual"][donor] < tv["qual"][r]:
                out["잠재·에디 옵션"].append((D.gid[f"장비:{s}"],
                                         {c: R[donor, c] for c in tv["valid"] + [tv["junk"]]}))

        for s in self.event_slots:                                         # ③ 이벤트 장비 (강도 구분 없음)
            if normal(s):
                gid = D.gid[f"장비:{s}"]
                ref = self._ref(("event", s), b, lambda: self.event[s])
                donor = ref[rng.integers(len(ref))]
                out["이벤트 장비"].append((gid, {c: R[donor, c] for c in np.where(D.raw_group == gid)[0]}))

        for gid, kind in self.single:                                      # ④ 헥사 ⑤ 심볼 ⑥ 유니온 레벨
            c = np.where(D.raw_group == gid)[0][0]
            ref = self._ref(("single", gid), b, allrows)
            donor = self._at(ref, R[ref, c], q)
            if R[donor, c] < R[r, c]:
                name = {"hexa": "헥사", "symbol": "심볼", "union_level": "유니온 레벨"}[kind]
                out[name].append((gid, {c: R[donor, c]}))

        if self.champ is not None:                                         # ⑦ 유니온 챔피언 (칸 전체)
            key = ci["챔피언_등급합"]
            ref = self._ref(("champ",), b, allrows)
            donor = self._at(ref, R[ref, key], q)
            if R[donor, key] < R[r, key]:
                out["유니온 챔피언"].append((self.champ, {c: R[donor, c] for c in np.where(D.raw_group == self.champ)[0]}))
        return out

    def make(self, rows, q, kmin, kmax, seed):
        """캐릭터마다 약점 k개. 반환: 캐릭터 번호, 바뀐 원래 값, 약점 칸(최대 3, 없으면 -1), 약점 종류 번호"""
        rng = np.random.default_rng(seed)
        keep_rows, raws, gids, types = [], [], [], []
        for r in rows:
            k = int(rng.integers(kmin, kmax + 1))
            cands = self.candidates(r, q, rng)
            x = self.D.raw[r].copy()
            g_list, t_list = [], []
            for _ in range(k):
                avail = {t: [c for c in cs if c[0] not in g_list] for t, cs in cands.items()}
                avail = [(t, cs) for t, cs in avail.items() if cs]
                if not avail:
                    break
                t, cs = avail[rng.integers(len(avail))]
                gid, newvals = cs[rng.integers(len(cs))]
                for c, v in newvals.items():
                    x[c] = v
                g_list.append(gid)
                t_list.append(TYPES.index(t))
            if g_list:
                keep_rows.append(r)
                raws.append(x)
                gids.append(g_list + [-1] * (3 - len(g_list)))
                types.append(t_list + [-1] * (3 - len(t_list)))
        return dict(rows=np.array(keep_rows), raw=np.array(raws), gids=np.array(gids), types=np.array(types))


def load_tests(D, which="val", path=OUT):
    """저장된 시험지 읽기: {조건 이름: dict(rows, X(표준화), gids, types)}"""
    d = np.load(path)
    tests = {}
    for i, (name, _, _, _) in enumerate(CONDITIONS):
        p = f"{which}{i}_"
        tests[name] = dict(rows=d[p + "rows"], X=D.standardize(d[p + "raw"].astype(np.float64)),
                           gids=d[p + "gids"], types=d[p + "types"])
    return tests


# ---------------- ② 채점 도구 ----------------
def logo_expect(predict, X, gidx):
    """칸을 하나씩 가리고(0 = 평균으로 채움) 그 칸의 기대값을 모은다. predict: (n, 482) -> (n, 482)"""
    E = np.empty_like(X)
    for idx in gidx:
        Xm = X.copy()
        Xm[:, idx] = 0.0
        E[:, idx] = predict(Xm)[:, idx]
    return E


def calibrate(E, X):
    """평소 오차: 정상 캐릭터에서 (기대값 - 실제값)의 표준편차, 특징마다"""
    return np.maximum((E - X).std(0), S_FLOOR)


def group_scores(E, X, s, D):
    """칸 점수 = 칸 안 특징들의 '기대보다 부족한 정도' 중 최댓값"""
    gap = (E - X) / s * D.sign
    gap[:, D.sign == 0] = -np.inf
    return np.stack([gap[:, idx].max(1) for idx in D.gidx], 1)


def to_ranks(S):
    """점수가 클수록 1위"""
    order = np.argsort(-S, axis=1, kind="stable")
    rk = np.empty_like(order)
    rk[np.arange(len(S))[:, None], order] = np.arange(1, S.shape[1] + 1)
    return rk


def evaluate(expect, D, rows, tests, s):
    """
    expect: X -> 칸을 가리고 구한 기대값 E (모델마다 다름)
    rows  : 시험지를 만든 정상 캐릭터들 (순위 상승 계산용)
    s     : 평소 오차 (검증 데이터의 정상 캐릭터로 맞춘 것)
    """
    X0 = D.X[rows]
    E0 = expect(X0)
    rank0 = to_ranks(group_scores(E0, X0, s, D))
    pos = {r: i for i, r in enumerate(rows)}
    res = {"가린 칸 복원 오차": float(np.mean((E0 - X0) ** 2))}
    for name, T in tests.items():
        rank = to_ranks(group_scores(expect(T["X"]), T["X"], s, D))
        hit, top1, gain, base = [], [], [], []
        by_type = {t: [] for t in TYPES}
        for i, (r, gl, tl) in enumerate(zip(T["rows"], T["gids"], T["types"])):
            k = int((gl >= 0).sum())
            for g, t in zip(gl[:k], tl[:k]):
                h = rank[i, g] <= k + 2
                hit.append(h)
                top1.append(rank[i, g] == 1)
                gain.append(rank0[pos[r], g] - rank[i, g])
                base.append((k + 2) / D.G)
                by_type[TYPES[t]].append(h)
        res[name] = {"짚은 비율": float(np.mean(hit)), "무작위 기준": float(np.mean(base)),
                     "1위 비율": float(np.mean(top1)), "순위 상승": float(np.mean(gain)), "약점 수": len(hit),
                     "종류별": {t: (float(np.mean(v)) if v else float("nan"), len(v)) for t, v in by_type.items()}}
    return res


def format_results(results):
    """여러 모델의 evaluate 결과를 표로"""
    names = list(results)
    L = ["가린 칸 복원 오차 (낮을수록 좋음): " + "  ".join(f"{n} {results[n]['가린 칸 복원 오차']:.3f}" for n in names)]
    for cond, _, _, _ in CONDITIONS:
        r0 = results[names[0]][cond]
        L.append(f"\n[{cond}] 약점 {r0['약점 수']}개, 짚은 비율 (무작위 기준 {r0['무작위 기준']:.3f})")
        L.append(f"  {'모델':<12s}{'짚은 비율':>10s}{'1위 비율':>10s}{'순위 상승':>10s}")
        for n in names:
            r = results[n][cond]
            L.append(f"  {n:<12s}{r['짚은 비율']:10.3f}{r['1위 비율']:10.3f}{r['순위 상승']:+10.1f}")
        L.append("  종류별 짚은 비율")
        L.append(f"    {'종류':<12s}" + "".join(f"{n:>12s}" for n in names) + "   (약점 수)")
        for t in TYPES:
            L.append(f"    {t:<12s}" + "".join(f"{results[n][cond]['종류별'][t][0]:12.3f}" for n in names)
                     + f"   ({r0['종류별'][t][1]})")
    return "\n".join(L)


# ---------------- 실행: 시험지 만들기 + 장치 점검 ----------------
def main():
    D = Step1()
    W = Weakener(D)
    out, save = [], {}
    p = out.append
    p("[2단계] 평가 장치")
    p(f"\n전투력대 5개 (경계 {[f'{e / 1e8:g}억' for e in CP_EDGES]}), 이벤트 장비 대상 부위: {W.event_slots}")
    p(f"점수에서 빼는 특징 (입력에는 사용): {sorted(set(D.cols.tolist()) & NEUTRAL)}")
    p(f"부호를 뒤집는 특징 (많을수록 나쁨): 이벤트장비, 무의미줄 {int((D.sign < 0).sum())}개")

    for which in ("val", "test"):
        rows = D.rows(which)
        for i, (name, q, kmin, kmax) in enumerate(CONDITIONS):
            T = W.make(rows, q, kmin, kmax, seed=SEED + 100 * i + (0 if which == "val" else 1000))
            for k, v in T.items():
                save[f"{which}{i}_{k}"] = v
            cnt = Counter(TYPES[t] for t in T["types"].ravel() if t >= 0)
            p(f"\n[{'검증' if which == 'val' else '테스트'} 시험지 {name}] 캐릭터 {len(T['rows'])}명 / 대상 {len(rows)}명, "
              f"약점 {sum(cnt.values())}개")
            p("   " + "  ".join(f"{t} {cnt.get(t, 0)}" for t in TYPES))
            if which == "val" and i == 0:
                ex_rows = T
    np.savez_compressed(OUT, **save)

    # 약점 예시 (검증 1개·명확에서 종류마다 1개)
    p("\n약점 예시 (검증 1개·명확, 바뀐 값만 / 원래 단위)")
    shown = set()
    for i in range(len(ex_rows["rows"])):
        t = ex_rows["types"][i, 0]
        if t in shown:
            continue
        shown.add(t)
        r, g = ex_rows["rows"][i], ex_rows["gids"][i, 0]
        before, after = D.raw[r], ex_rows["raw"][i]
        ch = [j for j in np.where(D.raw_group == g)[0] if before[j] != after[j]]
        desc = ", ".join(f"{D.raw_cols[j].split('|')[-1]} {before[j]:g}->{after[j]:g}" for j in ch[:4])
        more = f" 외 {len(ch) - 4}개" if len(ch) > 4 else ""
        p(f"   [{TYPES[t]}] {D.world[r]} {D.name[r]} (전투력 {D.cp[r] / 1e8:.2f}억) {D.group_names[g]}: {desc}{more}")

    # ③ 장치 점검: '모든 값이 평균이어야 한다' (기대값 = 0) 기준
    val = D.rows("val")
    tests = load_tests(D, "val")
    expect_mean = lambda X: np.zeros_like(X)
    s = calibrate(expect_mean(D.X[val]), D.X[val])
    res = {"평균 기준": evaluate(expect_mean, D, val, tests, s)}
    p("\n장치 점검: '모든 값이 평균이어야 한다'고 보는 기준 (비교 모델 아님)")
    p(format_results(res))

    with open("step2_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\n-> {OUT}, step2_report.txt")


if __name__ == "__main__":
    main()
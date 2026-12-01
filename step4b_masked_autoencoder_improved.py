"""
4단계 보완: 마스킹 오토인코더 고치기 (A -> A+B -> A+B+C 를 하나씩 더해 가며)

  python step4b_masked_autoencoder_improved.py
  (step4_masked_autoencoder.py 까지 실행한 폴더에서. 1차 결과·모델 파일과 3단계 모델 파일을 읽는다)
  CPU로 학습 12번 (1번에 1~3분), 전체 20~30분 (25 epoch마다 진행 상황을 출력)

왜 고치나 (1차 결과에서 찾은 원인)
  1차 마스킹 AE(0.330)가 선형 회귀(0.378)에게 졌고, 특히 심볼(-0.174)·유니온 레벨(-0.169)·헥사에서 많이 졌다.
  이 칸들은 특징이 1개뿐이다. 손실을 '특징 단위'로 평균하면 장비 25칸(특징 402개)이 손실의 83%를 차지하고,
  헥사·심볼·유니온 레벨 28칸(전체 칸의 47%)은 6%밖에 안 된다 -> 모델이 장비만 열심히 맞히게 된다.
  선형 회귀는 칸마다 따로 학습해서 이 문제가 없다.

무엇을 바꾸나 (구조 482 -> 512 -> 64 -> 512 -> 482, 학습 설정은 1차와 같음)
  A. 칸마다 손실 균등: 가린 칸마다 '칸 안 특징의 평균 오차'를 구한 뒤 칸끼리 평균 -> 칸 하나 = 같은 무게
     (멈추는 기준도 같은 방식으로 잰 '칸 평균 가린 칸 복원 오차')
  B. 가림 표시 입력: '이 칸을 가렸다'(칸 59개의 0/1)를 입력 옆에 붙인다 (원래 MAE의 마스크 토큰과 같은 역할).
     1차에서는 '가려서 0'과 '원래 평균값이라 0'을 모델이 구분할 수 없었다
  C. 가리는 비율 더 낮게: 5% / 10% / 15% 중 고르기 (1차에서 후보 끝 값인 15%가 골라졌고, 실제 쓰임은 1칸만 가림)

고르는 규칙 (결과 보기 전에 정함)
  - 시험지 점수로는 고르지 않는다. 검증 정상 캐릭터의 '칸 평균 가린 칸 복원 오차'(시드 3개 평균)로만 고른다
  - 비교를 위해 선형 회귀·PCA·1차 마스킹 AE도 같은 '칸 평균' 오차를 다시 재서 나란히 적는다
  - 1차 결과는 다시 학습하지 않고 1차 파일을 읽는다

결과
  step4b_masked_autoencoder_improved_report.txt    보고서 (단계별 표, 종류별 표, 2×2, 앤레요)
  step4b_masked_autoencoder_improved_results.json  채점 숫자 (단계별, 시드별) + 학습 기록
  step4b_masked_autoencoder_improved_model.pt      최종 설정의 모델 3개 + 평소 오차
  step4b_masked_autoencoder_improved_curve.png     최종 설정의 학습 곡선
"""
import copy
import json
import time

import numpy as np
import torch
from torch import nn

from step2_weakness_evaluation import (Step1, load_tests, logo_expect, calibrate, evaluate, format_results,
                                       CONDITIONS, TYPES)
from step3_pca import weak_top
from step4_basic_autoencoder import (AE, make_predict, mean_std, pm, load_result, plot_curves, print_mine,
                                     HIDDEN, BOTTLENECK, LR, BATCH, MAX_EPOCHS, PATIENCE, SEEDS, TOP,
                                     PCA_RESULTS, LR_RESULTS)

STAGES = [("A", 0.15, True, False),            # (이름, 가리는 비율, 칸마다 손실 균등, 가림 표시 입력)
          ("A+B", 0.15, True, True)]
C_RATIOS = [0.05, 0.10]                        # C: A+B에 더해 볼 비율 (15%는 A+B 그 자체)
BASIC_RESULTS = "step4_basic_autoencoder_results.json"
MASKED_RESULTS = "step4_masked_autoencoder_results.json"
MASKED_MODEL = "step4_masked_autoencoder_model.pt"
PCA_MODEL = "step3_pca_model.npz"
LR_MODEL = "step3_linear_regression_model.npz"
OUT = "step4b_masked_autoencoder_improved"


# ---------------- 모델 ----------------
class AE2(nn.Module):
    """1차 AE와 같은 구조. use_ind=True면 입력 옆에 '가림 표시'(칸 59개 0/1)를 붙인다"""

    def __init__(self, d, n_cells, use_ind):
        super().__init__()
        self.use_ind = use_ind
        d_in = d + (n_cells if use_ind else 0)
        self.encoder = nn.Sequential(nn.Linear(d_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, BOTTLENECK))
        self.decoder = nn.Sequential(nn.ReLU(), nn.Linear(BOTTLENECK, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, d))

    def forward(self, x, m):
        if self.use_ind:
            x = torch.cat([x, m], 1)
        return self.decoder(self.encoder(x))


def make_expect(model, D):
    """칸을 하나씩 가리고(0) 가림 표시도 그 칸만 1로 해서 그 칸의 기대값을 모은다 (2단계 logo_expect와 같은 일)"""
    gidx_t = [torch.as_tensor(idx, dtype=torch.long) for idx in D.gidx]

    def expect(X):
        model.eval()
        Xt = torch.as_tensor(X, dtype=torch.float32)
        E = np.empty_like(X, dtype=np.float64)
        with torch.no_grad():
            for g, idx in enumerate(gidx_t):
                Xm = Xt.clone()
                Xm[:, idx] = 0.0
                m = torch.zeros(len(Xt), D.G)
                m[:, g] = 1.0
                E[:, D.gidx[g]] = model(Xm, m)[:, idx].double().numpy()
        return E
    return expect


def masked_errors(E, X, D):
    """가린 칸 복원 오차 두 가지: (특징 평균 = 1차·선형 회귀와 같은 값, 칸 평균 = 칸마다 같은 무게)"""
    se = (E - X) ** 2
    return float(se.mean()), float(np.mean([se[:, idx].mean() for idx in D.gidx]))


# ---------------- 학습 ----------------
def train_v2(D, ratio, seed, balanced, use_ind, label):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr, val = D.rows("train"), D.rows("val")
    Xtr = torch.tensor(D.X[tr], dtype=torch.float32)
    Xv = D.X[val]
    cell = torch.as_tensor(D.feat_group, dtype=torch.long)                # 특징 -> 칸 번호
    counts = torch.bincount(cell, minlength=D.G).float()                  # 칸마다 특징 수

    model = AE2(Xtr.shape[1], D.G, use_ind)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    expect = make_expect(model, D)
    best, best_state, best_epoch, wait, hist = np.inf, None, 0, 0, []
    t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        total = 0.0
        for i in range(0, len(Xtr), BATCH):
            xb = Xtr[perm[i:i + BATCH]]
            cm = torch.rand(len(xb), D.G, generator=gen) < ratio                # 가릴 칸 (캐릭터 × 칸)
            empty = torch.nonzero(~cm.any(1)).squeeze(1)                        # 하나도 안 가려진 캐릭터 -> 1칸
            if len(empty):
                cm[empty, torch.randint(D.G, (len(empty),), generator=gen)] = True
            fm = cm[:, cell]                                                    # 칸 -> 특징 단위
            out = model(xb.masked_fill(fm, 0.0), cm.float())
            se = (out - xb) ** 2
            if balanced:                                                        # A: 칸마다 평균 -> 가린 칸끼리 평균
                cell_err = torch.zeros(len(xb), D.G).index_add_(1, cell, se) / counts
                loss = cell_err[cm].mean()
            else:                                                               # 1차: 가린 특징끼리 평균
                loss = se[fm].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        fe, ce = masked_errors(expect(Xv), Xv, D)
        hist.append(dict(epoch=ep, train=total / len(Xtr), val_masked=fe, val_masked_cell=ce))
        monitor = ce if balanced else fe
        if monitor < best - 1e-5:
            best, best_state, best_epoch, wait = monitor, copy.deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
        if ep % 25 == 0:
            print(f"    ... epoch {ep}: 학습 손실 {hist[-1]['train']:.3f}, 가린 칸 복원 특징 평균 {fe:.3f} / 칸 평균 {ce:.3f}"
                  f" (지금까지 {time.time() - t0:.0f}초)", flush=True)
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    sec = time.time() - t0
    fe, ce = masked_errors(expect(Xv), Xv, D)
    info = dict(history=hist, best_epoch=best_epoch, epochs=ep, seconds=sec, val_masked=fe, val_masked_cell=ce)
    print(f"  {label} 시드 {seed}: {ep} epoch 학습, {best_epoch} epoch 모델 사용, "
          f"가린 칸 복원 특징 평균 {fe:.3f} / 칸 평균 {ce:.3f} ({sec:.0f}초)", flush=True)
    return model, info


def score(D, expect, tests):
    """3단계·1차와 같은 채점 + 칸 평균 오차 추가"""
    val = D.rows("val")
    Xv = D.X[val]
    Ev = expect(Xv)
    s = calibrate(Ev, Xv)
    res = evaluate(expect, D, val, tests, s)
    res["칸 평균 복원 오차"] = masked_errors(Ev, Xv, D)[1]
    return s, res


# ---------------- 실행 ----------------
def main():
    D = Step1()
    tests = load_tests(D, "val")
    val = D.rows("val")
    Xv = D.X[val]
    print(f"마스킹 AE 보완: A, A+B (15%), A+B 비율 {[f'{q:.0%}' for q in C_RATIOS]} × 시드 {SEEDS}")

    # 비교 대상: 칸 평균 오차를 같은 방식으로 다시 잰다
    ref = {}
    ref["평균 기준"] = masked_errors(np.zeros_like(Xv), Xv, D)
    pm_ = np.load(PCA_MODEL)
    pca_pred = lambda X: (X - pm_["center"]) @ pm_["V"].T @ pm_["V"] + pm_["center"]
    ref["PCA 64"] = masked_errors(logo_expect(pca_pred, Xv, D.gidx), Xv, D)
    lm = np.load(LR_MODEL)
    lr_pred = lambda X: X @ lm["B"] + lm["c"]
    ref["선형 회귀"] = masked_errors(logo_expect(lr_pred, Xv, D.gidx), Xv, D)
    ck = torch.load(MASKED_MODEL)
    first_cell = []
    for st in ck["states"]:
        m1 = AE(ck["d"])
        m1.load_state_dict(st)
        first_cell.append(masked_errors(logo_expect(make_predict(m1), Xv, D.gidx), Xv, D)[1])
    pj, lj, bj, mj = (load_result(p) for p in (PCA_RESULTS, LR_RESULTS, BASIC_RESULTS, MASKED_RESULTS))

    # A, A+B, A+B(5%, 10%) 학습
    configs = [(n, q, b, u) for n, q, b, u in STAGES] + [(f"A+B {q:.0%}", q, True, True) for q in C_RATIOS]
    runs = {}
    for name, q, bal, ind in configs:
        runs[name] = []
        for sd in SEEDS:
            model, info = train_v2(D, q, sd, bal, ind, name)
            expect = make_expect(model, D)
            s, res = score(D, expect, tests)
            runs[name].append(dict(seed=sd, model=model, info=info, expect=expect, s=s, res=res))
    agg = {n: mean_std([r["res"] for r in runs[n]]) for n in runs}

    # C: A+B의 비율 고르기 (칸 평균 가린 칸 복원 오차, 시드 평균)
    c_names = {0.15: "A+B", **{q: f"A+B {q:.0%}" for q in C_RATIOS}}
    best_q = min(c_names, key=lambda q: agg[c_names[q]][0]["칸 평균 복원 오차"])
    final = c_names[best_q]
    m, sdv = agg[final]
    chosen = runs[final]

    # 앤레요
    mean_expect = lambda X: np.zeros_like(X)
    mean_s = calibrate(mean_expect(Xv), Xv)
    mine = {}
    r0 = chosen[0]
    for r in np.where(D.mine == 1)[0]:
        Xr = D.X[r][None]
        nm = str(D.name[r])
        mine[nm] = dict(final=weak_top(D, r0["expect"](Xr)[0], D.X[r], r0["s"], r, TOP))
        if lj and nm in lj.get("mine", {}):
            mine[nm]["lr"] = lj["mine"][nm]["lr"]
        if mj and nm in mj.get("mine", {}):
            mine[nm]["first"] = mj["mine"][nm]["mae"]

    # ---------- 저장 ----------
    config = dict(structure=f"482(+59)-{HIDDEN}-{BOTTLENECK}-{HIDDEN}-482", lr=LR, batch=BATCH,
                  max_epochs=MAX_EPOCHS, patience=PATIENCE, seeds=SEEDS, final=final, mask_ratio=best_q,
                  balanced_loss=True, mask_indicator=True, select="검증 칸 평균 가린 칸 복원 오차")
    torch.save({"config": config, "d": int(D.X.shape[1]), "n_cells": int(D.G),
                "states": [r["model"].state_dict() for r in chosen],
                "s": [torch.tensor(r["s"]) for r in chosen], "cols": [str(c) for c in D.cols]}, OUT + "_model.pt")
    with open(OUT + "_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": "마스킹 AE 보완", "config": config, "result": m, "result_std": sdv,
                   "reference_masked_error": {k: dict(feature=v[0], cell=v[1]) for k, v in ref.items()},
                   "first_cell_error": first_cell,
                   "stages": {n: dict(result=agg[n][0], result_std=agg[n][1],
                                      seeds=[dict(seed=r["seed"], result=r["res"],
                                                  **{k: v for k, v in r["info"].items() if k != "history"})
                                             for r in runs[n]]) for n in runs},
                   "history": {f"{n}_{r['seed']}": r["info"]["history"] for n in runs for r in runs[n]},
                   "mine": mine}, f, ensure_ascii=False, indent=1)
    refs = {"val_masked_cell": [(ref["선형 회귀"][1], "선형 회귀"), (float(np.mean(first_cell)), "1차 마스킹 AE")]}
    fig_msg = plot_curves([(f"시드 {r['seed']}", r["info"]["history"]) for r in chosen],
                          [("train", f"학습 손실 ({final}, 칸마다 균등)"),
                           ("val_masked_cell", "검증: 칸 평균 가린 칸 복원 오차 (멈추는 기준)"),
                           ("val_masked", "검증: 특징 평균 가린 칸 복원 오차 (1차와 같은 기준)")],
                          f"마스킹 오토인코더 보완 ({final}) 학습 곡선", OUT + "_curve.png", refs)

    # ---------- 보고서 ----------
    out = []
    p = out.append
    p("[4단계 보완] 마스킹 오토인코더 고치기 (A -> A+B -> A+B+C)")
    p("\n① 바꾼 것")
    p("   A  칸마다 손실 균등: 가린 칸마다 칸 안 평균 오차 -> 칸끼리 평균 (장비 칸만 열심히 맞히지 않게)")
    p("   B  가림 표시 입력: 칸 59개의 '가렸음' 0/1을 입력에 붙임 (빈칸과 원래 평균값을 구분하게)")
    p(f"   C  가리는 비율 5% / 10% / 15% 중 고르기 -> {best_q:.0%} 선택"
      + ("  ※ 후보 끝 값" if best_q in (min(c_names), max(c_names)) else ""))
    p("   고르는 기준: 검증 '칸 평균 가린 칸 복원 오차' (시험지 점수로는 고르지 않음)")

    p("\n② 단계별 결과 (검증, AE는 시드 3개 평균 ± 편차)")
    p(f"   {'설정':<16s}{'복원(특징평균)':>14s}{'복원(칸평균)':>13s}" + "".join(f"{c[0]:>16s}" for c in CONDITIONS))

    def row(name, fe, ce, res, sd=None):
        cells = "".join(f"{res[c[0]]['짚은 비율']:>9.3f}" + (f" ± {sd[c[0]]['짚은 비율']:.3f}" if sd else "       ")
                        for c in CONDITIONS)
        p(f"   {name:<16s}{fe:>14.3f}{ce:>13.3f}{cells}")
    if lj:
        row("선형 회귀", *ref["선형 회귀"], lj["result"])
    if pj:
        row("PCA 64", *ref["PCA 64"], pj["result"])
    if mj:
        row("1차 마스킹 AE", mj["result"]["가린 칸 복원 오차"], float(np.mean(first_cell)), mj["result"], mj["result_std"])
    for n, _, _, _ in configs:
        a, sd = agg[n]
        row(n + (" <- 최종" if n == final else ""), a["가린 칸 복원 오차"], a["칸 평균 복원 오차"], a, sd)
    p("   ※ 'A+B' = 15%. C는 A+B를 5% / 10% / 15%로 바꿔 본 것")

    p("\n③ 종류별 짚은 비율 (1개·명확)")
    cols = [("선형 회귀", lj["result"] if lj else None), ("1차", mj["result"] if mj else None),
            ("A", agg["A"][0]), ("A+B", agg["A+B"][0]), ("최종", m)]
    cols = [(n, r) for n, r in cols if r is not None]
    p(f"   {'종류':<12s}" + "".join(f"{n:>10s}" for n, _ in cols) + "   (약점 수)")
    for t in TYPES:
        p(f"   {t:<12s}" + "".join(f"{r['1개·명확']['종류별'][t][0]:>10.3f}" for _, r in cols)
          + f"   ({int(m['1개·명확']['종류별'][t][1])})")

    p(f"\n④ 최종({final}) vs 선형 회귀")
    p(pm("최종", m, sdv))
    if lj:
        for c, _, _, _ in CONDITIONS:
            lr_v = lj["result"][c]["짚은 비율"]
            vs = [r["res"][c]["짚은 비율"] for r in chosen]
            p(f"   {c}: 시드별 {' / '.join(f'{v:.3f}' for v in vs)} vs 선형 회귀 {lr_v:.3f}"
              f" -> 시드 {len(vs)}개 중 {sum(v > lr_v for v in vs)}개가 더 높음")

    p("\n   전체 채점표 (최종 = 시드 3개 평균)")
    table = {"평균 기준": evaluate(mean_expect, D, val, tests, mean_s)}
    for label, j in (("PCA 64", pj), ("선형 회귀", lj), ("기본 AE", bj), ("마스킹AE 1차", mj)):
        if j:
            table[label] = j["result"]
    table["마스킹AE 최종"] = m
    p(format_results(table))

    p("\n⑤ 2×2 표 (검증, 3위 안 짚은 비율, 비선형·가리기 있음 = 최종)")
    get = lambda j, c: (j["result"][c]["짚은 비율"] if j else float("nan"))
    for c, _, _, _ in CONDITIONS:
        pca_v, lr_v, b_v, m_v = get(pj, c), get(lj, c), get(bj, c), m[c]["짚은 비율"]
        p(f"   [{c}]  선형: PCA {pca_v:.3f} -> 선형 회귀 {lr_v:.3f} (가리기 {lr_v - pca_v:+.3f})"
          f"  |  비선형: 기본 AE {b_v:.3f} -> 마스킹 AE {m_v:.3f} (가리기 {m_v - b_v:+.3f})"
          f"  |  비선형 효과(가리기 있음) {m_v - lr_v:+.3f}")

    p(f"\n⑥ 본인 캐릭터 부족한 칸 상위 {TOP}개 (최종은 시드 0 모델)")
    print_mine(p, mine, (("마스킹 AE 최종", "final"), ("마스킹 AE 1차", "first"), ("선형 회귀", "lr")))
    p(f"\n{fig_msg}")

    with open(OUT + "_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out))
    print(f"\n-> {OUT}_report.txt, {OUT}_results.json, {OUT}_model.pt, {OUT}_curve.png")


if __name__ == "__main__":
    main()
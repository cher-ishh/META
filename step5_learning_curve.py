"""
5단계: 학습 곡선 - 데이터를 늘리면 마스킹 AE가 선형 회귀를 따라잡을까?

  python step5_learning_curve.py
  (step4b_masked_autoencoder_improved.py 까지 있는 폴더에서 실행)
  CPU로 15~25분 (마스킹 AE 학습 12번)

무엇인가
  학습 인원을 1,000 / 2,000 / 4,000 / 6,301명(전부)으로 바꿔 가며 같은 모델을 다시 학습하고 채점한다.
  인원이 늘 때 점수가 어떻게 변하는지 보면, 데이터를 더 모았을 때 어떻게 될지 짐작할 수 있다.

왜 하나
  최종 마스킹 AE(0.354)가 선형 회귀(0.378)보다 낮다. 딥러닝은 보통 데이터가 많을수록 유리하므로
  - 인원이 늘수록 두 선의 차이가 줄어든다 -> 데이터를 더 모으면(4만 명 수집) 따라잡을 가능성이 있다
  - 차이가 그대로거나 두 선이 평평하다      -> 데이터를 늘려도 소용이 적다

하는 일
  ① 인원마다 3번 반복 (반복 r: 학습 캐릭터 중 무작위 n명, 마스킹 AE 시드 r). 6,301명은 전원이라 뽑기 차이 없음
  ② 선형 회귀: 3단계와 같음. 규제 강도는 인원마다 검증 가린 칸 복원 오차로 다시 고른다 (후보 6개)
  ③ 마스킹 AE: 4단계 보완의 최종 설정(A+B, 15%)과 같은 코드(train_v2)로 학습
  ④ 채점: 검증 시험지 3종 (3·4단계와 같음). 표준화 기준과 검증·시험지는 그대로 둔다 (학습 인원만 바뀜)
  ⑤ 점검: 6,301명 결과가 3단계 선형 회귀·4단계 보완 결과와 같은지 확인

결과
  step5_learning_curve_report.txt    보고서 (인원별 표, 차이 변화, 6,301명 점검)
  step5_learning_curve_results.json  숫자 (인원별·반복별)
  step5_learning_curve.png           그래프 (가로: 학습 인원, 세로: 짚은 비율 / 칸 평균 가린 칸 복원 오차)
"""
import copy
import json

import numpy as np

from step2_weakness_evaluation import Step1, load_tests, logo_expect, CONDITIONS, TYPES
from step3_linear_regression import GroupRidge, ALPHAS
from step4_basic_autoencoder import mean_std, load_result
from step4b_masked_autoencoder_improved import train_v2, make_expect, masked_errors, score

SIZES = [1000, 2000, 4000]          # + 전원 (6,301)
REPEATS = [0, 1, 2]
RATIO, BALANCED, INDICATOR = 0.15, True, True      # 4단계 보완 최종 설정 (A+B)
LR_RESULTS = "step3_linear_regression_results.json"
MAE_RESULTS = "step4b_masked_autoencoder_improved_results.json"
OUT = "step5_learning_curve"


def subset_view(D, rows):
    """학습 캐릭터만 rows로 바꾼 D (검증·테스트·표준화 기준은 그대로)"""
    D2 = copy.copy(D)
    D2.rows = lambda which: rows if which == "train" else D.rows(which)
    return D2


def fit_lr(D2, Xv):
    """3단계와 같은 방식: 규제 강도를 검증 가린 칸 복원 오차(특징 평균)로 고른다"""
    model = GroupRidge(D2.X[D2.rows("train")], D2.gidx)
    sweep = {a: masked_errors(logo_expect(model.fit(a).predict, Xv, D2.gidx), Xv, D2)[0] for a in ALPHAS}
    best = min(sweep, key=sweep.get)
    model.fit(best)
    return model, best


def plot(sizes, agg, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        return "matplotlib이 없어 그림을 건너뜀"
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if f in names:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [(lambda r: r["1개·명확"]["짚은 비율"], "약점 짚은 비율 (1개·명확, 높을수록 좋음)"),
              (lambda r: r["칸 평균 복원 오차"], "칸 평균 가린 칸 복원 오차 (낮을수록 좋음)")]
    for ax, (get, title) in zip(axes, panels):
        for model, color in (("선형 회귀", "#4C72B0"), ("마스킹 AE", "#DD8452")):
            m = [get(agg[n][model][0]) for n in sizes]
            s = [get(agg[n][model][1]) for n in sizes]
            ax.errorbar(sizes, m, yerr=s, marker="o", capsize=4, lw=1.8, color=color, label=model)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{n:,}" for n in sizes])
        ax.set_xlabel("학습 인원 (명, 로그 눈금)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("학습 곡선: 데이터 양에 따른 선형 회귀 vs 마스킹 AE (검증, 3번 반복 평균 ± 편차)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"그림 저장: {path}"


def main():
    D = Step1()
    tests = load_tests(D, "val")
    tr_all = D.rows("train")
    Xv = D.X[D.rows("val")]
    sizes = SIZES + [len(tr_all)]
    print(f"학습 곡선: 학습 인원 {sizes} × 반복 {len(REPEATS)}번 (선형 회귀 + 마스킹 AE A+B {RATIO:.0%})")

    runs = {n: {"선형 회귀": [], "마스킹 AE": []} for n in sizes}
    for n in sizes:
        for r in REPEATS:
            rows = tr_all if n == len(tr_all) else np.sort(np.random.default_rng(r).choice(tr_all, n, replace=False))
            D2 = subset_view(D, rows)
            lr, alpha = fit_lr(D2, Xv)
            _, res_lr = score(D2, lambda X: logo_expect(lr.predict, X, D2.gidx), tests)
            res_lr["규제 강도"] = alpha
            runs[n]["선형 회귀"].append(res_lr)
            print(f"  {n:,}명 반복 {r}: 선형 회귀 (규제 강도 {alpha:g}) 1개·명확 {res_lr['1개·명확']['짚은 비율']:.3f}",
                  flush=True)
            model, info = train_v2(D2, RATIO, r, BALANCED, INDICATOR, f"마스킹 AE {n:,}명")
            _, res_m = score(D2, make_expect(model, D2), tests)
            res_m["사용 epoch"] = info["best_epoch"]
            runs[n]["마스킹 AE"].append(res_m)
            print(f"  {n:,}명 반복 {r}: 마스킹 AE 1개·명확 {res_m['1개·명확']['짚은 비율']:.3f}", flush=True)
    agg = {n: {k: mean_std(v) for k, v in runs[n].items()} for n in sizes}

    # ---------- 저장 ----------
    with open(OUT + "_results.json", "w", encoding="utf-8") as f:
        json.dump({"sizes": sizes, "repeats": REPEATS, "mae_setting": dict(ratio=RATIO, balanced=BALANCED,
                                                                            indicator=INDICATOR),
                   "result": {str(n): {k: dict(mean=agg[n][k][0], std=agg[n][k][1], runs=runs[n][k])
                                       for k in runs[n]} for n in sizes}}, f, ensure_ascii=False, indent=1)
    fig_msg = plot(sizes, agg, OUT + ".png")

    # ---------- 보고서 ----------
    out = []
    p = out.append
    p("[5단계] 학습 곡선: 데이터를 늘리면 마스킹 AE가 선형 회귀를 따라잡을까?")
    p(f"\n설정: 학습 인원 {[f'{n:,}' for n in sizes]}, 인원마다 3번 반복 (뽑는 사람·시드를 바꿈), 검증 시험지로 채점")
    p(f"      마스킹 AE = 4단계 보완 최종(A+B, {RATIO:.0%}), 선형 회귀 = 3단계와 같음 (규제 강도는 인원마다 다시 고름)")

    for c, _, _, _ in CONDITIONS:
        p(f"\n① [{c}] 짚은 비율 (평균 ± 편차)")
        p(f"   {'학습 인원':>9s}{'선형 회귀':>18s}{'마스킹 AE':>18s}{'차이(AE-선형)':>15s}")
        for n in sizes:
            l, ls = agg[n]["선형 회귀"][0][c]["짚은 비율"], agg[n]["선형 회귀"][1][c]["짚은 비율"]
            m, ms = agg[n]["마스킹 AE"][0][c]["짚은 비율"], agg[n]["마스킹 AE"][1][c]["짚은 비율"]
            p(f"   {n:>9,d}{l:>11.3f} ± {ls:.3f}{m:>11.3f} ± {ms:.3f}{m - l:>+15.3f}")

    p("\n② 칸 평균 가린 칸 복원 오차 (낮을수록 좋음)")
    p(f"   {'학습 인원':>9s}{'선형 회귀':>18s}{'마스킹 AE':>18s}{'차이(AE-선형)':>15s}{'선형 규제 강도':>16s}")
    for n in sizes:
        l, ls = agg[n]["선형 회귀"][0]["칸 평균 복원 오차"], agg[n]["선형 회귀"][1]["칸 평균 복원 오차"]
        m, ms = agg[n]["마스킹 AE"][0]["칸 평균 복원 오차"], agg[n]["마스킹 AE"][1]["칸 평균 복원 오차"]
        alphas = "/".join(f"{r['규제 강도']:g}" for r in runs[n]["선형 회귀"])
        p(f"   {n:>9,d}{l:>11.3f} ± {ls:.3f}{m:>11.3f} ± {ms:.3f}{m - l:>+15.3f}{alphas:>16s}")

    p("\n③ 차이가 줄어드는가 (1개·명확, 마스킹 AE - 선형 회귀)")
    gaps = [agg[n]["마스킹 AE"][0]["1개·명확"]["짚은 비율"] - agg[n]["선형 회귀"][0]["1개·명확"]["짚은 비율"]
            for n in sizes]
    p("   " + "  ->  ".join(f"{n:,}명 {g:+.3f}" for n, g in zip(sizes, gaps)))
    # 인원을 2배로 늘릴 때마다 점수가 얼마나 오르나 (log2(인원)에 대한 기울기)
    x = np.log2(sizes)
    for k in ("선형 회귀", "마스킹 AE"):
        y = [agg[n][k][0]["1개·명확"]["짚은 비율"] for n in sizes]
        slope = np.polyfit(x, y, 1)[0]
        p(f"   {k}: 인원 2배마다 짚은 비율 {slope:+.3f}")
    sl = np.polyfit(x, gaps, 1)
    p(f"   차이: 인원 2배마다 {sl[0]:+.3f}")
    if sl[0] > 0:
        n_cross = 2 ** (-sl[1] / sl[0])
        p(f"   (참고) 지금 추세가 그대로 이어진다고 단순히 늘려 보면 약 {n_cross:,.0f}명에서 차이 0"
          f"  ※ 4개 점으로 그은 직선의 연장이라 매우 불확실함")
    else:
        p("   (참고) 인원이 늘어도 차이가 줄지 않는 추세")
    p("   4만 명 수집 시 최종 약 1만 6천 명 (학습 약 1만 1천 명) 예상")

    p("\n④ 점검: 전원(6,301명) 결과가 앞 단계와 같은가 (같은 PC에서 실행했다면 같아야 함)")
    lj, mj = load_result(LR_RESULTS), load_result(MAE_RESULTS)
    full = sizes[-1]
    if lj:
        a = agg[full]["선형 회귀"][0]["1개·명확"]["짚은 비율"]
        p(f"   선형 회귀: 이번 {a:.4f} / 3단계 {lj['result']['1개·명확']['짚은 비율']:.4f}")
    if mj:
        a = agg[full]["마스킹 AE"][0]["1개·명확"]["짚은 비율"]
        p(f"   마스킹 AE: 이번 {a:.4f} / 4단계 보완 A+B {mj['stages']['A+B']['result']['1개·명확']['짚은 비율']:.4f}")

    p("\n⑤ 종류별 짚은 비율 (1개·명확, 선형 회귀 / 마스킹 AE)")
    p(f"   {'종류':<12s}" + "".join(f"{n:>16,d}" for n in sizes))
    for t in TYPES:
        p(f"   {t:<12s}" + "".join(f"{agg[n]['선형 회귀'][0]['1개·명확']['종류별'][t][0]:>9.3f} / "
                                     f"{agg[n]['마스킹 AE'][0]['1개·명확']['종류별'][t][0]:.3f}" for n in sizes))
    p(f"\n{fig_msg}")

    with open(OUT + "_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out))
    print(f"\n-> {OUT}_report.txt, {OUT}_results.json, {OUT}.png")


if __name__ == "__main__":
    main()
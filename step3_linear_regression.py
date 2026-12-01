"""
3단계 (2/2): 선형 회귀 (릿지)  - 2×2 표의 '선형 · 가리기 있음' 칸

  python step3_linear_regression.py
  (step1_data.npz, step2_weakness.npz, step2_weakness_evaluation.py, step3_pca.py 와 같은 폴더에서 실행)
  step3_pca.py를 먼저 실행해 두면 보고서에 PCA 결과도 나란히 나온다 (없어도 실행됨)

무엇인가
  칸마다 '나머지 칸의 특징 -> 이 칸의 특징'을 맞히는 선형 회귀를 하나씩 만든다 (칸 59개 -> 회귀 59개).
  릿지 = 계수가 너무 커지지 않게 벌점을 주는 선형 회귀. 특징끼리 겹치는 정보가 많을 때 결과가 흔들리지 않게 한다.

왜 쓰나
  처음부터 '그 칸을 못 보는 상태'로 학습하므로 가리기가 있는 선형 모델이다.
  PCA와 비교하면 '가리기가 필요한가', 4단계 마스킹 오토인코더와 비교하면 '비선형이 필요한가'를 볼 수 있다.

하는 일
  ① 칸마다 릿지 회귀 학습 (학습 캐릭터 6,301명). 그 칸의 특징은 입력에서 뺀다
  ② 규제 강도(벌점 크기)를 후보 6개 중에서 고른다:
     검증 정상 캐릭터에서 칸을 가리고 복원했을 때의 오차가 가장 작은 값 (시험지 점수로는 고르지 않음)
     칸 59개에 같은 값 하나를 쓴다 (4단계 오토인코더도 설정 한 벌로 모든 칸을 맞히므로)
  ③ 평소 오차를 검증 정상 캐릭터로 맞추고, 검증 시험지 3종을 채점한다 (2단계 evaluate)
  ④ 본인 캐릭터(앤레요)의 부족한 칸 상위 5개

구현 메모
  회귀 59개를 482×482 행렬 B 하나에 담는다. B의 '칸 g 열'에는 칸 g 회귀의 계수가 들어가고,
  칸 g 자신의 행은 0이다 (= 자기 칸을 못 본다). 그래서 예측 = X @ B + c 한 번으로 59개 회귀를 동시에 계산한다.

결과
  step3_linear_regression_report.txt    보고서 (규제 강도별 오차, 평균 기준·PCA와 나란히 놓은 채점표, 앤레요)
  step3_linear_regression_results.json  채점 숫자 (4단계 2×2 표용)
  step3_linear_regression_model.npz     학습된 B, c, 규제 강도 + 평소 오차 (7단계 앤레요 분석용)
"""
import json
import os

import numpy as np

from step2_weakness_evaluation import Step1, load_tests, logo_expect, calibrate, evaluate, format_results
from step3_pca import weak_top

ALPHAS = [0.1, 1, 10, 100, 1000, 10000]     # 규제 강도 후보
TOP = 5
PCA_RESULTS = "step3_pca_results.json"


class GroupRidge:
    """칸마다 '나머지 칸 -> 이 칸' 릿지 회귀. 회귀 59개를 행렬 B 하나에 담는다"""

    def __init__(self, Xtr, gidx):
        self.mu = Xtr.mean(0)
        Xc = Xtr - self.mu
        self.gram = Xc.T @ Xc                    # 482×482, 규제 강도마다 다시 계산하지 않게 미리
        self.gidx = gidx
        self.n_feat = Xtr.shape[1]

    def fit(self, alpha):
        F = self.n_feat
        B = np.zeros((F, F))
        for idx in self.gidx:
            o = np.setdiff1d(np.arange(F), idx)  # 이 칸을 뺀 나머지 특징
            A = self.gram[np.ix_(o, o)] + alpha * np.eye(len(o))
            B[np.ix_(o, idx)] = np.linalg.solve(A, self.gram[np.ix_(o, idx)])
        self.B, self.alpha = B, alpha
        self.c = self.mu - self.mu @ B           # 절편
        return self

    def predict(self, X):
        return X @ self.B + self.c


def main():
    D = Step1()
    tr, val = D.rows("train"), D.rows("val")
    tests = load_tests(D, "val")
    me = np.where(D.mine == 1)[0]
    Xv = D.X[val]

    # ① ~ ② 규제 강도 고르기 (검증 정상 캐릭터의 가린 칸 복원 오차)
    model = GroupRidge(D.X[tr], D.gidx)
    sweep = {}
    for a in ALPHAS:
        E = logo_expect(model.fit(a).predict, Xv, D.gidx)
        sweep[a] = float(np.mean((E - Xv) ** 2))
    best = min(sweep, key=sweep.get)
    model.fit(best)

    # ③ 채점 (평균 기준도 같이)
    expect = lambda X: logo_expect(model.predict, X, D.gidx)
    s = calibrate(expect(Xv), Xv)
    res = evaluate(expect, D, val, tests, s)

    mean_expect = lambda X: np.zeros_like(X)
    mean_s = calibrate(mean_expect(Xv), Xv)
    mean_res = evaluate(mean_expect, D, val, tests, mean_s)

    table = {"평균 기준": mean_res}
    if os.path.exists(PCA_RESULTS):
        with open(PCA_RESULTS, encoding="utf-8") as f:
            pj = json.load(f)
        table[pj["model"]] = pj["result"]
    table["선형 회귀"] = res

    # ④ 앤레요
    mine = {}
    for r in me:
        Xr = D.X[r][None]
        mine[str(D.name[r])] = dict(
            lr=weak_top(D, expect(Xr)[0], D.X[r], s, r, TOP),
            mean=weak_top(D, mean_expect(Xr)[0], D.X[r], mean_s, r, TOP))

    # 점검: 기대값이 지나치게 커지는 캐릭터가 있는지 (표준화 극단값 -56 영향)
    Ev = expect(Xv)
    big = np.abs(Ev).max(1)

    # ---------- 저장 ----------
    np.savez_compressed("step3_linear_regression_model.npz", alpha=best, B=model.B, c=model.c, s=s, cols=D.cols)
    with open("step3_linear_regression_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": "선형 회귀", "alpha": best, "alpha_sweep": {str(a): v for a, v in sweep.items()},
                   "result": res, "mean_baseline": mean_res, "mine": mine}, f, ensure_ascii=False, indent=1)

    # ---------- 보고서 ----------
    out = []
    p = out.append
    p("[3단계] 선형 회귀 · 릿지 (선형 · 가리기 있음)")
    p(f"\n① 학습: 학습 캐릭터 {len(tr)}명, 칸 {D.G}개마다 '나머지 칸 -> 이 칸' 회귀 (회귀 {D.G}개)")
    p("\n② 규제 강도 고르기 (검증 정상 캐릭터 {}명의 가린 칸 복원 오차, 낮을수록 좋음)".format(len(val)))
    for a in ALPHAS:
        p(f"   {a:>8g}   {sweep[a]:.4f}" + ("   <- 선택" if a == best else ""))
    if best in (ALPHAS[0], ALPHAS[-1]):
        p("   ※ 후보의 끝 값이 골라졌다 -> 범위를 넓혀 볼 필요가 있음")

    p("\n③ 검증 시험지 채점")
    p(format_results(table))

    p(f"\n   점검: 검증 캐릭터의 기대값(표준화) 절댓값 최대 {big.max():.1f}, "
      f"10을 넘는 캐릭터 {int((big > 10).sum())}명 / {len(val)}명")

    p(f"\n④ 본인 캐릭터 부족한 칸 상위 {TOP}개 (점수 = 기대보다 부족한 정도 / 평소 오차, 원래 단위로 기대 -> 실제)")
    for nm, v in mine.items():
        for label, key in (("선형 회귀", "lr"), ("평균 기준", "mean")):
            p(f"   [{nm} · {label}]")
            for i, (g, sc, c, e, x) in enumerate(v[key], 1):
                p(f"     {i}. {g:<36s} 점수 {sc:6.2f}   {c.split('|')[-1]}: 기대 {e:,.1f} -> 실제 {x:,.1f}")

    with open("step3_linear_regression_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print("\n-> step3_linear_regression_report.txt, step3_linear_regression_results.json, step3_linear_regression_model.npz")


if __name__ == "__main__":
    main()
"""
3단계 (1/2): PCA  - 2×2 표의 '선형 · 가리기 없음' 칸

  python step3_pca.py
  (step1_data.npz, step2_weakness.npz, step2_weakness_evaluation.py 와 같은 폴더에서 실행)

무엇인가
  PCA는 특징 482개를 서로 관계가 큰 방향 64개로 압축했다가 다시 482개로 펼치는 방법이다.
  = 층이 하나뿐이고 활성화 함수가 없는 오토인코더(선형 오토인코더)와 같다.
  압축 차원 64는 4단계 오토인코더의 병목(64)과 같게 맞춘다.

왜 쓰나
  4단계 '기본 오토인코더'(비선형 · 가리기 없음)와 비교해서 '비선형이 필요한가'를 보기 위해서다.
  가리고 학습하지 않으므로, 3단계 선형 회귀와 비교하면 '가리기가 필요한가'를 볼 수 있다.

하는 일
  ① 학습 캐릭터 6,301명으로 PCA를 학습한다 (특징 482개 -> 64차원)
  ② 칸 하나를 0으로 채운다 (표준화된 값이라 0 = 평균으로 채우기).
     압축 -> 복원한 값에서 그 칸을 읽어 '그 칸의 기대값'으로 쓴다. 칸 59개마다 반복 (2단계 logo_expect)
  ③ 평소 오차를 검증 정상 캐릭터로 맞추고, 검증 시험지 3종을 채점한다 (2단계 evaluate)
  ④ 참고: 16·32·128차원도 같은 방식으로 채점한다 (64가 적당했는지 보기 위해, 2×2 표에는 64만 씀)
  ⑤ 본인 캐릭터(앤레요)의 부족한 칸 상위 5개

결과
  step3_pca_report.txt    보고서 (설명 분산, 평균 기준과 나란히 놓은 채점표, 참고 차원, 앤레요)
  step3_pca_results.json  채점 숫자 (4단계에서 2×2 표를 만들 때 읽는다)
  step3_pca_model.npz     학습된 PCA + 평소 오차 (7단계 앤레요 분석용)
"""
import json

import numpy as np

from step2_weakness_evaluation import (Step1, load_tests, logo_expect, calibrate, evaluate,
                                       format_results, group_scores, CONDITIONS)

K = 64                      # 압축 차원 (4단계 오토인코더 병목과 같게)
K_REF = [16, 32, 128]       # 참고용 차원
TOP = 5                     # 앤레요 부족한 칸 몇 개


class PCA:
    """학습 데이터의 특잇값 분해로 구한 주성분 K개"""

    def __init__(self, Xtr, k):
        self.center = Xtr.mean(0)
        _, sv, Vt = np.linalg.svd(Xtr - self.center, full_matrices=False)
        var = sv ** 2
        self.ratio_all = var / var.sum()           # 성분별 설명 분산 비율 (전부)
        self.k = k
        self.V = Vt[:k]                            # (k, 482)

    def predict(self, X):
        """압축(482 -> k) 후 복원(k -> 482)"""
        Z = (X - self.center) @ self.V.T
        return Z @ self.V + self.center


def weak_top(D, E, X, s, r, top):
    """캐릭터 한 명의 부족한 칸 상위 top개: (칸 이름, 점수, 가장 부족한 특징, 기대값, 실제값) / 원래 단위"""
    S = group_scores(E[None], X[None], s, D)[0]
    gap = (E - X) / s * D.sign
    gap[D.sign == 0] = -np.inf
    out = []
    for g in np.argsort(-S, kind="stable")[:top]:
        j = D.gidx[g][np.argmax(gap[D.gidx[g]])]
        to_raw = lambda v: round(v * D.std[j] + D.mean[j], 6) + 0.0   # + 0.0: -0.0 표시 방지
        out.append((str(D.group_names[g]), float(S[g]), str(D.cols[j]), float(to_raw(E[j])), float(to_raw(X[j]))))
    return out


def main():
    D = Step1()
    tr, val = D.rows("train"), D.rows("val")
    tests = load_tests(D, "val")
    me = np.where(D.mine == 1)[0]

    def run(predict):
        expect = lambda X: logo_expect(predict, X, D.gidx)
        s = calibrate(expect(D.X[val]), D.X[val])
        return expect, s, evaluate(expect, D, val, tests, s)

    # 평균 기준 (2단계와 같음, 옆에 놓고 보기 위해)
    mean_expect, mean_s, mean_res = run(lambda X: np.zeros_like(X))

    # ① ~ ③ PCA 64
    pca = PCA(D.X[tr], K)
    expect, s, res = run(pca.predict)

    # ④ 참고 차원
    ref = {}
    for k in K_REF + [K]:
        if k == K:
            r_k = res
        else:
            _, _, r_k = run(PCA(D.X[tr], k).predict)
        ref[k] = dict(explained=float(pca.ratio_all[:k].sum()), result=r_k)

    # ⑤ 앤레요
    mine = {}
    for r in me:
        Xr = D.X[r][None]
        mine[str(D.name[r])] = dict(
            pca=weak_top(D, expect(Xr)[0], D.X[r], s, r, TOP),
            mean=weak_top(D, mean_expect(Xr)[0], D.X[r], mean_s, r, TOP))

    # ---------- 저장 ----------
    np.savez_compressed("step3_pca_model.npz", k=K, center=pca.center, V=pca.V,
                        explained_ratio=pca.ratio_all, s=s, cols=D.cols)
    with open("step3_pca_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": f"PCA {K}", "k": K, "result": res, "mean_baseline": mean_res,
                   "explained_variance": float(pca.ratio_all[:K].sum()),
                   "reference": {str(k): v for k, v in ref.items()}, "mine": mine},
                  f, ensure_ascii=False, indent=1)

    # ---------- 보고서 ----------
    out = []
    p = out.append
    p("[3단계] PCA (선형 · 가리기 없음)")
    p(f"\n① 학습: 학습 캐릭터 {len(tr)}명, 특징 {D.X.shape[1]}개 -> {K}차원")
    cum = np.cumsum(pca.ratio_all)
    p(f"   설명 분산 비율 (누적): " + " / ".join(f"{k}차원 {cum[k - 1]:.1%}" for k in [8, 16, 32, 64, 128, 256]))
    p(f"   {K}차원으로 원래 정보의 {cum[K - 1]:.1%}를 담는다. 90%를 담으려면 {int(np.searchsorted(cum, 0.9)) + 1}차원 필요")

    p("\n② ~ ③ 검증 시험지 채점 (칸을 0으로 채우고 압축·복원해서 그 칸의 기대값을 읽음)")
    p(format_results({"평균 기준": mean_res, f"PCA {K}": res}))

    p(f"\n④ 참고: 압축 차원별 결과 (2×2 표에는 {K}만 씀)")
    p(f"  {'차원':<6s}{'설명 분산':>10s}{'복원 오차':>10s}" + "".join(f"{c[0]:>12s}" for c in CONDITIONS))
    for k in sorted(ref):
        v = ref[k]
        p(f"  {k:<6d}{v['explained']:10.1%}{v['result']['가린 칸 복원 오차']:10.3f}"
          + "".join(f"{v['result'][c[0]]['짚은 비율']:12.3f}" for c in CONDITIONS))
    p(f"  (평균 기준 {mean_res['가린 칸 복원 오차']:.3f}"
      + "".join(f" / {c[0]} {mean_res[c[0]]['짚은 비율']:.3f}" for c in CONDITIONS) + ")")

    p(f"\n⑤ 본인 캐릭터 부족한 칸 상위 {TOP}개 (점수 = 기대보다 부족한 정도 / 평소 오차, 원래 단위로 기대 -> 실제)")
    for nm, v in mine.items():
        for label, key in ((f"PCA {K}", "pca"), ("평균 기준", "mean")):
            p(f"   [{nm} · {label}]")
            for i, (g, sc, c, e, x) in enumerate(v[key], 1):
                p(f"     {i}. {g:<36s} 점수 {sc:6.2f}   {c.split('|')[-1]}: 기대 {e:,.1f} -> 실제 {x:,.1f}")

    with open("step3_pca_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print("\n-> step3_pca_report.txt, step3_pca_results.json, step3_pca_model.npz")


if __name__ == "__main__":
    main()
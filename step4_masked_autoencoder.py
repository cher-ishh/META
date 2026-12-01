"""
4단계 (2/2): 마스킹 오토인코더 (최종 모델)  - 2×2 표의 '비선형 · 가리기 있음' 칸

  python step4_masked_autoencoder.py
  (step4_basic_autoencoder.py 와 3단계 파일들이 있는 폴더에서 실행.
   2×2 표를 채우려면 step3_pca.py, step3_linear_regression.py, step4_basic_autoencoder.py 를 먼저 실행해 둘 것)
  CPU로 학습 9번 (가리는 비율 3개 × 시드 3개), 1번에 1~4분, 전체 15~30분 (25 epoch마다 진행 상황을 출력)

무엇인가
  기본 오토인코더와 구조·학습 설정이 똑같고(482 -> 512 -> 64 -> 512 -> 482), 다른 점은 하나다:
  학습할 때 칸 몇 개를 무작위로 가리고(0 = 평균으로 채움), '가린 칸을 얼마나 잘 맞혔나'로만 손실을 계산한다.
  = Masked Autoencoder (He et al., CVPR 2022)의 방식을 캐릭터 스펙의 칸에 적용

왜 쓰나
  서비스가 실제로 하는 일('이 칸을 못 본다고 치면 얼마여야 하나')을 그대로 학습한다.
  다 보고 복원하는 기본 AE는 베끼기만 해도 손실이 줄어서 이 일을 배울 이유가 없다.
  선형 회귀(선형 · 가리기 있음)와 비교 -> '비선형이 도움이 되는가'

하는 일
  ① 가리는 비율 후보 15% / 30% / 50% × 시드 3개 = 9번 학습
     조기 종료: 검증 캐릭터의 '가린 칸 복원 오차'가 20 epoch 동안 나아지지 않으면 멈춤 (최대 300 epoch)
  ② 가리는 비율 고르기: 검증 '가린 칸 복원 오차'의 시드 3개 평균이 가장 낮은 것 (선형 회귀의 규제 강도와 같은 기준.
     시험지 점수로는 고르지 않음. 다른 비율의 시험지 점수는 참고로만 보고서에 적음)
  ③ 고른 비율의 시드 3개로 검증 시험지 3종 채점 (평균 ± 편차)
  ④ 2×2 표: PCA / 선형 회귀 / 기본 AE / 마스킹 AE
  ⑤ 본인 캐릭터(앤레요)의 부족한 칸 상위 5개 (고른 비율의 시드 0 모델, 선형 회귀와 나란히)

결과
  step4_masked_autoencoder_report.txt    보고서 (2×2 표 포함)
  step4_masked_autoencoder_results.json  채점 숫자 (비율별, 시드별) + 학습 기록
  step4_masked_autoencoder_model.pt      고른 비율의 모델 3개 + 평소 오차 (7단계 앤레요 분석용)
  step4_masked_autoencoder_curve.png     학습 곡선 (고른 비율, matplotlib이 있을 때)
"""
import json

import numpy as np
import torch

from step2_weakness_evaluation import Step1, load_tests, calibrate, evaluate, format_results, CONDITIONS
from step3_pca import weak_top
from step4_basic_autoencoder import (train_ae, evaluate_model, mean_std, pm, load_result, plot_curves, print_mine,
                                     HIDDEN, BOTTLENECK, LR, BATCH, MAX_EPOCHS, PATIENCE, SEEDS, TOP,
                                     PCA_RESULTS, LR_RESULTS)

RATIOS = [0.15, 0.30, 0.50]      # 가리는 비율 후보 (칸 59개 중 평균 약 9 / 18 / 30개)
BASIC_RESULTS = "step4_basic_autoencoder_results.json"


def main():
    D = Step1()
    tests = load_tests(D, "val")
    tr, val = D.rows("train"), D.rows("val")
    print(f"마스킹 AE 학습 (학습 {len(tr)}명, 검증 {len(val)}명, 가리는 비율 {RATIOS} × 시드 {SEEDS})")

    # ① 9번 학습 + 채점
    runs = {}
    for q in RATIOS:
        runs[q] = []
        for sd in SEEDS:
            model, info = train_ae(D, q, sd, f"마스킹 AE {q:.0%}")
            expect, s, res = evaluate_model(D, model, tests)
            runs[q].append(dict(seed=sd, model=model, info=info, expect=expect, s=s, res=res))
    agg = {q: mean_std([r["res"] for r in runs[q]]) for q in RATIOS}

    # ② 비율 고르기 (검증 가린 칸 복원 오차, 시드 평균)
    best_q = min(RATIOS, key=lambda q: agg[q][0]["가린 칸 복원 오차"])
    m, sdv = agg[best_q]
    chosen = runs[best_q]

    # 비교 대상
    Xv = D.X[val]
    mean_expect = lambda X: np.zeros_like(X)
    mean_s = calibrate(mean_expect(Xv), Xv)
    mean_res = evaluate(mean_expect, D, val, tests, mean_s)
    pj, lj, bj = load_result(PCA_RESULTS), load_result(LR_RESULTS), load_result(BASIC_RESULTS)
    table = {"평균 기준": mean_res}
    for j in (pj, lj, bj):
        if j:
            table[j["model"]] = j["result"]
    table["마스킹 AE"] = m

    # ⑤ 앤레요
    mine = {}
    r0 = chosen[0]
    for r in np.where(D.mine == 1)[0]:
        Xr = D.X[r][None]
        mine[str(D.name[r])] = dict(mae=weak_top(D, r0["expect"](Xr)[0], D.X[r], r0["s"], r, TOP),
                                    mean=weak_top(D, mean_expect(Xr)[0], D.X[r], mean_s, r, TOP))
        if lj and str(D.name[r]) in lj.get("mine", {}):
            mine[str(D.name[r])]["lr"] = lj["mine"][str(D.name[r])]["lr"]

    # ---------- 저장 ----------
    config = dict(structure=f"482-{HIDDEN}-{BOTTLENECK}-{HIDDEN}-482", activation="ReLU", lr=LR, batch=BATCH,
                  max_epochs=MAX_EPOCHS, patience=PATIENCE, seeds=SEEDS, ratios=RATIOS, mask_ratio=best_q,
                  early_stop="검증 가린 칸 복원 오차", loss="가린 칸 특징만의 평균 제곱 오차")
    torch.save({"config": config, "d": int(D.X.shape[1]), "states": [r["model"].state_dict() for r in chosen],
                "s": [torch.tensor(r["s"]) for r in chosen], "cols": [str(c) for c in D.cols]},
               "step4_masked_autoencoder_model.pt")
    with open("step4_masked_autoencoder_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": "마스킹 AE", "config": config, "result": m, "result_std": sdv,
                   "by_ratio": {str(q): dict(result=agg[q][0], result_std=agg[q][1],
                                             seeds=[dict(seed=r["seed"], result=r["res"],
                                                         **{k: v for k, v in r["info"].items() if k != "history"})
                                                    for r in runs[q]])
                                for q in RATIOS},
                   "history": {f"{q}_{r['seed']}": r["info"]["history"] for q in RATIOS for r in runs[q]},
                   "mean_baseline": mean_res, "mine": mine}, f, ensure_ascii=False, indent=1)
    refs = {"val_masked": ([(pj["result"]["가린 칸 복원 오차"], "PCA 64")] if pj else [])
            + ([(lj["result"]["가린 칸 복원 오차"], "선형 회귀")] if lj else [])
            + ([(bj["result"]["가린 칸 복원 오차"], "기본 AE")] if bj else [])}
    fig_msg = plot_curves([(f"시드 {r['seed']}", r["info"]["history"]) for r in chosen],
                          [("train", f"학습 손실 (가린 칸만, {best_q:.0%} 가림)"),
                           ("val_masked", "검증: 가린 칸 복원 오차 (멈추는 기준)")],
                          "마스킹 오토인코더 학습 곡선", "step4_masked_autoencoder_curve.png", refs)

    # ---------- 보고서 ----------
    out = []
    p = out.append
    p("[4단계] 마스킹 오토인코더 (비선형 · 가리기 있음, 최종 모델)")
    p(f"\n① 설정: 기본 AE와 같음 ({config['structure']}, ReLU, Adam {LR}, 배치 {BATCH}, "
      f"최대 {MAX_EPOCHS} epoch, {PATIENCE} epoch 멈춤)")
    p("   다른 점: 학습 때 칸을 무작위로 가리고(0으로 채움), 가린 칸 특징만으로 손실 계산. "
      "조기 종료도 검증 가린 칸 복원 오차로")

    p("\n② 가리는 비율 고르기 (검증 가린 칸 복원 오차, 시드 3개 평균 ± 편차, 낮을수록 좋음)")
    p(f"   {'비율':<6s}{'가린 칸 복원 오차':>18s}{'평균 epoch':>10s}" + "".join(f"{c[0]:>12s}" for c in CONDITIONS)
      + "   (시험지 점수는 참고, 고르는 데 쓰지 않음)")
    for q in RATIOS:
        mq, sq = agg[q]
        ep = np.mean([r["info"]["best_epoch"] for r in runs[q]])
        p(f"   {q:<6.0%}{mq['가린 칸 복원 오차']:>11.4f} ± {sq['가린 칸 복원 오차']:.4f}{ep:>10.0f}"
          + "".join(f"{mq[c[0]]['짚은 비율']:>12.3f}" for c in CONDITIONS) + ("   <- 선택" if q == best_q else ""))
    if best_q in (RATIOS[0], RATIOS[-1]):
        p("   ※ 후보의 끝 값이 골라졌다 -> 범위를 넓혀 볼 필요가 있음")
    p(f"   {fig_msg}")

    p(f"\n③ 검증 시험지 채점 (마스킹 AE = 가리는 비율 {best_q:.0%}, 시드 3개 평균)")
    p(format_results(table))
    p("\n   시드 3개 평균 ± 표준편차")
    if bj:
        p(pm("기본 AE", bj["result"], bj["result_std"]))
    p(pm("마스킹 AE", m, sdv))
    if lj:
        for c, _, _, _ in CONDITIONS:
            lr_v = lj["result"][c]["짚은 비율"]
            seeds_v = [r["res"][c]["짚은 비율"] for r in chosen]
            above = sum(v > lr_v for v in seeds_v)
            p(f"   {c}: 마스킹 AE 시드별 {' / '.join(f'{v:.3f}' for v in seeds_v)} vs 선형 회귀 {lr_v:.3f}"
              f" -> 시드 {len(seeds_v)}개 중 {above}개가 선형 회귀보다 높음")

    p("\n④ 2×2 표 (검증, 3위 안 짚은 비율)")
    have = all([pj, lj, bj])
    if not have:
        p("   ※ 3단계·기본 AE 결과 파일이 없어 일부 칸이 비어 있음. 앞 단계 코드를 먼저 실행할 것")
    get = lambda j, c: (j["result"][c]["짚은 비율"] if j else float("nan"))
    for c, _, _, _ in CONDITIONS:
        pca_v, lr_v, b_v, m_v = get(pj, c), get(lj, c), get(bj, c), m[c]["짚은 비율"]
        p(f"\n   [{c}]")
        p(f"   {'':<10s}{'가리기 없음':>16s}{'가리기 있음':>16s}{'가리기 효과':>12s}")
        p(f"   {'선형':<10s}{'PCA ' + format(pca_v, '.3f'):>16s}{'선형 회귀 ' + format(lr_v, '.3f'):>16s}{lr_v - pca_v:>+12.3f}")
        p(f"   {'비선형':<10s}{'기본 AE ' + format(b_v, '.3f'):>16s}{'마스킹 AE ' + format(m_v, '.3f'):>16s}{m_v - b_v:>+12.3f}")
        p(f"   {'비선형 효과':<10s}{b_v - pca_v:>+16.3f}{m_v - lr_v:>+16.3f}")
    p("\n   가리기 효과 = 같은 줄에서 오른쪽 - 왼쪽 / 비선형 효과 = 같은 열에서 아래 - 위")

    p(f"\n⑤ 본인 캐릭터 부족한 칸 상위 {TOP}개 (마스킹 AE는 비율 {best_q:.0%}의 시드 0 모델)")
    print_mine(p, mine, (("마스킹 AE", "mae"), ("선형 회귀", "lr"), ("평균 기준", "mean")))

    with open("step4_masked_autoencoder_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out))
    print("\n-> step4_masked_autoencoder_report.txt, step4_masked_autoencoder_results.json, "
          "step4_masked_autoencoder_model.pt, step4_masked_autoencoder_curve.png")


if __name__ == "__main__":
    main()
    
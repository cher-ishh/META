"""
4단계 (1/2): 기본 오토인코더  - 2×2 표의 '비선형 · 가리기 없음' 칸

  python step4_basic_autoencoder.py
  (step1_data.npz, step2_weakness.npz, step2_weakness_evaluation.py, step3_pca.py 와 같은 폴더에서 실행.
   step3_pca_results.json 이 있으면 보고서에 PCA도 나란히 나온다)
  CPU로 시드 1개에 1~3분, 전체 5~10분 (25 epoch마다 진행 상황을 출력)

무엇인가
  오토인코더 = 입력을 작은 차원(64)으로 압축했다가 다시 펼치는 신경망.
  구조: 특징 482 -> 512 -> 64 -> 512 -> 482 (층 사이에 ReLU = 비선형)
  PCA와 하는 일은 같고(압축 -> 복원), 차이는 비선형이라는 것 하나다.

왜 쓰나
  PCA(선형 · 가리기 없음)와 비교 -> '비선형이 도움이 되는가'
  마스킹 오토인코더(비선형 · 가리기 있음)와 비교 -> '가리기가 필요한가' (구조·학습 설정이 같고 가리기만 다름)

하는 일
  ① 학습 캐릭터 6,301명으로 '입력 전체 -> 입력 전체' 복원을 학습한다 (Adam, 배치 256)
  ② 조기 종료: 검증 캐릭터의 '전체 복원 오차'(이 모델의 학습 목표)가 20 epoch 동안 나아지지 않으면 멈추고,
     가장 좋았던 시점의 모델로 되돌린다 (최대 300 epoch)
     학습 곡선용으로 '가린 칸 복원 오차'도 매 epoch 기록한다 (멈추는 기준으로는 쓰지 않음)
  ③ 채점: PCA와 같다. 칸을 0으로 채우고 복원해서 그 칸의 기대값을 읽는다 (2단계 logo_expect, evaluate)
  ④ 시드(시작값) 3개로 3번 학습해서 평균 ± 편차로 보고한다 (딥러닝은 시작값에 따라 결과가 조금씩 달라서)
  ⑤ 본인 캐릭터(앤레요)의 부족한 칸 상위 5개 (시드 0 모델)

결과
  step4_basic_autoencoder_report.txt    보고서
  step4_basic_autoencoder_results.json  채점 숫자 (평균·편차·시드별) + 학습 기록 (마스킹 AE 보고서의 2×2 표가 읽는다)
  step4_basic_autoencoder_model.pt      학습된 모델 3개 + 평소 오차 (7단계 앤레요 분석용)
  step4_basic_autoencoder_curve.png     학습 곡선 (matplotlib이 있을 때)

이 파일의 AE, train_ae, evaluate_model, mean_std, plot_curves, pm 은 step4_masked_autoencoder.py 가 불러 쓴다.
"""
import copy
import json
import os
import time

import numpy as np
import torch
from torch import nn

from step2_weakness_evaluation import Step1, load_tests, logo_expect, calibrate, evaluate, format_results, CONDITIONS
from step3_pca import weak_top

HIDDEN, BOTTLENECK = 512, 64     # 482 -> 512 -> 64 -> 512 -> 482 (병목 64 = PCA 차원과 같게)
LR = 1e-3                        # Adam 학습률 (흔히 쓰는 기본값)
BATCH = 256
MAX_EPOCHS = 300
PATIENCE = 20                    # 이만큼 나아지지 않으면 멈춤
MASKED_EVERY = 5                 # 기본 AE: 가린 칸 복원 오차(학습 곡선용)를 몇 epoch마다 계산할지
SEEDS = [0, 1, 2]
TOP = 5
PCA_RESULTS = "step3_pca_results.json"
LR_RESULTS = "step3_linear_regression_results.json"


# ---------------- 모델 ----------------
class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, BOTTLENECK))
        self.decoder = nn.Sequential(nn.ReLU(), nn.Linear(BOTTLENECK, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, d))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def make_predict(model):
    """numpy (n, 482) -> numpy (n, 482). 2단계 logo_expect가 부른다"""
    def predict(X):
        model.eval()
        with torch.no_grad():
            return model(torch.as_tensor(X, dtype=torch.float32)).double().numpy()
    return predict


def masked_error(predict, X, D):
    """가린 칸 복원 오차: 칸을 하나씩 가리고(0) 복원한 값과 실제 값의 평균 제곱 오차 (2단계 evaluate와 같은 값)"""
    E = logo_expect(predict, X, D.gidx)
    return float(np.mean((E - X) ** 2))


# ---------------- 학습 ----------------
def train_ae(D, mask_ratio, seed, label):
    """
    mask_ratio = 0   : 기본 AE. 입력 전체 -> 전체 복원, 손실 = 모든 특징의 평균 제곱 오차. 조기 종료 = 검증 전체 복원 오차
    mask_ratio > 0   : 마스킹 AE. 캐릭터마다 칸을 이 비율만큼 무작위로 가리고(0 = 평균으로 채움),
                       손실 = 가린 칸 특징만의 평균 제곱 오차. 조기 종료 = 검증 가린 칸 복원 오차
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr, val = D.rows("train"), D.rows("val")
    Xtr = torch.tensor(D.X[tr], dtype=torch.float32)
    Xv = D.X[val]
    Xv_t = torch.tensor(Xv, dtype=torch.float32)
    cell = torch.as_tensor(D.feat_group, dtype=torch.long)     # 특징 -> 칸 번호

    model = AE(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    predict = make_predict(model)
    best, best_state, best_epoch, wait, hist = np.inf, None, 0, 0, []
    t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        total = 0.0
        for i in range(0, len(Xtr), BATCH):
            xb = Xtr[perm[i:i + BATCH]]
            if mask_ratio > 0:
                cm = torch.rand(len(xb), D.G, generator=gen) < mask_ratio          # 가릴 칸 (캐릭터 × 칸)
                empty = torch.nonzero(~cm.any(1)).squeeze(1)                     # 하나도 안 가려진 캐릭터 -> 1칸 가림
                if len(empty):
                    cm[empty, torch.randint(D.G, (len(empty),), generator=gen)] = True
                fm = cm[:, cell]                                                 # 칸 -> 특징 단위로 펼침
                out = model(xb.masked_fill(fm, 0.0))
                loss = ((out - xb)[fm] ** 2).mean()                              # 가린 칸만으로 손실
            else:
                loss = ((model(xb) - xb) ** 2).mean()                            # 전체 복원
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            v_full = float(((model(Xv_t) - Xv_t) ** 2).mean())
        # 가린 칸 복원 오차는 계산이 무겁다 (칸 59개 × 검증 1,289명).
        # 마스킹 AE는 멈추는 기준이라 매 epoch, 기본 AE는 학습 곡선용이라 5 epoch마다
        v_mask = masked_error(predict, Xv, D) if (mask_ratio > 0 or ep == 1 or ep % MASKED_EVERY == 0) else None
        hist.append(dict(epoch=ep, train=total / len(Xtr), val_full=v_full, val_masked=v_mask))

        monitor = v_mask if mask_ratio > 0 else v_full
        if monitor < best - 1e-5:
            best, best_state, best_epoch, wait = monitor, copy.deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
        if ep % 25 == 0:
            print(f"    ... epoch {ep}: 학습 손실 {hist[-1]['train']:.3f}, 검증 전체 복원 {v_full:.3f}"
                  + (f", 가린 칸 복원 {v_mask:.3f}" if v_mask is not None else "")
                  + f" (지금까지 {time.time() - t0:.0f}초)", flush=True)
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)                       # 가장 좋았던 시점으로 되돌림
    sec = time.time() - t0
    with torch.no_grad():
        v_full = float(((model(Xv_t) - Xv_t) ** 2).mean())
    info = dict(history=hist, best_epoch=best_epoch, epochs=ep, seconds=sec,
                val_full=v_full, val_masked=masked_error(predict, Xv, D))
    print(f"  {label} 시드 {seed}: {ep} epoch 학습, {best_epoch} epoch 모델 사용, "
          f"검증 전체 복원 {info['val_full']:.3f} / 가린 칸 복원 {info['val_masked']:.3f} ({sec:.0f}초)", flush=True)
    return model, info


def evaluate_model(D, model, tests):
    """3단계와 같은 채점: 평소 오차를 검증 정상 캐릭터로 맞추고 검증 시험지 3종 채점"""
    val = D.rows("val")
    predict = make_predict(model)
    expect = lambda X: logo_expect(predict, X, D.gidx)
    s = calibrate(expect(D.X[val]), D.X[val])
    return expect, s, evaluate(expect, D, val, tests, s)


# ---------------- 시드 3개 묶기 ----------------
def _agg(items, fn):
    a = items[0]
    if isinstance(a, dict):
        return {k: _agg([x[k] for x in items], fn) for k in a}
    if isinstance(a, (list, tuple)):
        return [_agg([x[i] for x in items], fn) for i in range(len(a))]
    return float(fn(np.array(items, dtype=float)))


def mean_std(results):
    """evaluate 결과 여러 개 -> (평균, 표준편차), 구조는 evaluate 결과와 같음"""
    return _agg(results, np.mean), _agg(results, np.std)


def pm(name, m, sd):
    """'모델: 조건별 짚은 비율 평균 ± 편차' 한 줄"""
    return (f"  {name:<12s} 가린 칸 복원 {m['가린 칸 복원 오차']:.3f} ± {sd['가린 칸 복원 오차']:.3f}"
            + "".join(f" | {c[0]} {m[c[0]]['짚은 비율']:.3f} ± {sd[c[0]]['짚은 비율']:.3f}" for c in CONDITIONS))


def load_result(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------- 학습 곡선 그림 ----------------
def plot_curves(histories, panels, title, path, refs=None):
    """
    histories: [(이름, history)]  panels: [(기록 키, 제목)]  refs: {기록 키: [(값, 이름)]} 가로 점선
    matplotlib이 없으면 그림만 건너뛴다
    """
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
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8))
    for ax, (key, sub) in zip(np.atleast_1d(axes), panels):
        for name, h in histories:
            pts = [(e["epoch"], e[key]) for e in h if e[key] is not None]
            ax.plot([a for a, _ in pts], [b for _, b in pts], label=name, lw=1.4)
        for v, lab in (refs or {}).get(key, []):
            ax.axhline(v, ls="--", lw=1, color="gray")
            ax.text(ax.get_xlim()[1], v, f" {lab} {v:.3f}", va="bottom", ha="right", fontsize=8, color="gray")
        ax.set_title(sub)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"그림 저장: {path}"


def print_mine(p, mine, labels):
    for nm, v in mine.items():
        for label, key in labels:
            if key not in v:
                continue
            p(f"   [{nm} · {label}]")
            for i, (g, sc, c, e, x) in enumerate(v[key], 1):
                p(f"     {i}. {g:<36s} 점수 {sc:6.2f}   {c.split('|')[-1]}: 기대 {e:,.1f} -> 실제 {x:,.1f}")


# ---------------- 실행 ----------------
def main():
    D = Step1()
    tests = load_tests(D, "val")
    tr, val = D.rows("train"), D.rows("val")
    print(f"기본 AE 학습 (학습 {len(tr)}명, 검증 {len(val)}명, 시드 {SEEDS})")

    runs = []
    for sd in SEEDS:
        model, info = train_ae(D, 0.0, sd, "기본 AE")
        expect, s, res = evaluate_model(D, model, tests)
        runs.append(dict(seed=sd, model=model, info=info, expect=expect, s=s, res=res))
    m, sdv = mean_std([r["res"] for r in runs])

    # 비교용: 평균 기준, PCA
    Xv = D.X[val]
    mean_expect = lambda X: np.zeros_like(X)
    mean_s = calibrate(mean_expect(Xv), Xv)
    mean_res = evaluate(mean_expect, D, val, tests, mean_s)
    table = {"평균 기준": mean_res}
    pj = load_result(PCA_RESULTS)
    if pj:
        table[pj["model"]] = pj["result"]
    table["기본 AE"] = m

    # 앤레요 (시드 0 모델)
    mine = {}
    r0 = runs[0]
    for r in np.where(D.mine == 1)[0]:
        Xr = D.X[r][None]
        mine[str(D.name[r])] = dict(ae=weak_top(D, r0["expect"](Xr)[0], D.X[r], r0["s"], r, TOP),
                                    mean=weak_top(D, mean_expect(Xr)[0], D.X[r], mean_s, r, TOP))

    # ---------- 저장 ----------
    config = dict(structure=f"482-{HIDDEN}-{BOTTLENECK}-{HIDDEN}-482", activation="ReLU", lr=LR, batch=BATCH,
                  max_epochs=MAX_EPOCHS, patience=PATIENCE, seeds=SEEDS, mask_ratio=0.0,
                  early_stop="검증 전체 복원 오차")
    torch.save({"config": config, "d": int(D.X.shape[1]), "states": [r["model"].state_dict() for r in runs],
                "s": [torch.tensor(r["s"]) for r in runs], "cols": [str(c) for c in D.cols]},
               "step4_basic_autoencoder_model.pt")
    with open("step4_basic_autoencoder_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": "기본 AE", "config": config, "result": m, "result_std": sdv,
                   "seeds": [dict(seed=r["seed"], result=r["res"],
                                  **{k: v for k, v in r["info"].items() if k != "history"}) for r in runs],
                   "history": {str(r["seed"]): r["info"]["history"] for r in runs},
                   "mean_baseline": mean_res, "mine": mine}, f, ensure_ascii=False, indent=1)
    lr_j = load_result(LR_RESULTS)
    refs = {"val_masked": ([(pj["result"]["가린 칸 복원 오차"], "PCA 64")] if pj else [])
            + ([(lr_j["result"]["가린 칸 복원 오차"], "선형 회귀")] if lr_j else [])}
    fig_msg = plot_curves([(f"시드 {r['seed']}", r["info"]["history"]) for r in runs],
                          [("train", "학습 손실 (전체 복원)"), ("val_full", "검증: 전체 복원 오차 (멈추는 기준)"),
                           ("val_masked", "검증: 가린 칸 복원 오차 (참고)")],
                          "기본 오토인코더 학습 곡선", "step4_basic_autoencoder_curve.png", refs)

    # ---------- 보고서 ----------
    out = []
    p = out.append
    p("[4단계] 기본 오토인코더 (비선형 · 가리기 없음)")
    p(f"\n① 설정: 구조 {config['structure']} (ReLU), Adam 학습률 {LR}, 배치 {BATCH}, "
      f"최대 {MAX_EPOCHS} epoch, {PATIENCE} epoch 동안 나아지지 않으면 멈춤")
    p("   학습 목표: 입력 전체 -> 입력 전체 (가리기 없음)")
    p("\n② 시드별 학습 결과")
    p(f"   {'시드':<5s}{'학습 epoch':>10s}{'사용 epoch':>10s}{'전체 복원':>10s}{'가린 칸 복원':>12s}"
      f"{'가린 칸 최저(epoch)':>20s}{'1개·명확':>10s}")
    for r in runs:
        h = r["info"]["history"]
        lo = min((e for e in h if e["val_masked"] is not None), key=lambda e: e["val_masked"])
        p(f"   {r['seed']:<5d}{r['info']['epochs']:>10d}{r['info']['best_epoch']:>10d}{r['info']['val_full']:>10.3f}"
          f"{r['info']['val_masked']:>12.3f}{lo['val_masked']:>14.3f} ({lo['epoch']:>3d}){r['res']['1개·명확']['짚은 비율']:>10.3f}")
    p(f"   ※ '가린 칸 최저' = 학습 중 가린 칸 복원 오차가 가장 낮았던 값 ({MASKED_EVERY} epoch마다 계산). 사용한 모델의 값보다 많이 낮으면,")
    p("     전체 복원을 잘할수록 가린 칸은 오히려 못 맞히게 된다는 뜻 (0으로 채운 칸을 베껴 복원)")
    p(f"   {fig_msg}")

    p("\n③ 검증 시험지 채점 (기본 AE = 시드 3개 평균)")
    p(format_results(table))
    p("\n   시드 3개 평균 ± 표준편차")
    p(pm("기본 AE", m, sdv))

    p(f"\n⑤ 본인 캐릭터 부족한 칸 상위 {TOP}개 (기본 AE는 시드 0 모델)")
    print_mine(p, mine, (("기본 AE", "ae"), ("평균 기준", "mean")))

    with open("step4_basic_autoencoder_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out))
    print("\n-> step4_basic_autoencoder_report.txt, step4_basic_autoencoder_results.json, "
          "step4_basic_autoencoder_model.pt, step4_basic_autoencoder_curve.png")


if __name__ == "__main__":
    main()
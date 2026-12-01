"""
최종 마스킹 오토인코더 연결부. app.py는 load()와 cell_scores()만 부른다.
보고서(step4b ⑥ 본인 캐릭터 부족한 칸)와 똑같은 방식으로 계산한다.

  모델      step4b_masked_autoencoder_improved_model.pt 의 시드 0 모델 (보고서와 같음)
  입력 준비  app_ref.npz 의 남긴 특징 482개 · 학습 평균 · 학습 표준편차 (step1_data.npz와 같은 값)
            app_ref.npz가 없으면 step1_data.npz를 읽는다
  기대값    칸을 하나씩 가리고(0) 가림 표시도 그 칸만 1 (step4b make_expect와 같음)
  칸 점수   칸 안 특징들의 (기대 - 실제) / 평소 오차 × 방향 중 최댓값 (step2 group_scores와 같음)

확인 명령 (API 안 씀, step1_data.npz가 있는 PC에서만):
    python model_adapter.py check
    -> 본인 캐릭터 상위 5개가 보고서와 같으면 성공 (하의 3.22 / 상의 2.93 / 망토 2.79 / 무기 2.61 / 신발 2.46)
"""
import json
import os
import sys

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
STEP1 = os.path.join(HERE, "step1_data.npz")          # 비공개 (캐릭터별 데이터 포함)
APP_REF = os.path.join(HERE, "app_ref.npz")           # 공개용 (make_app_ref.py로 만듦)
MODEL = os.path.join(HERE, "step4b_masked_autoencoder_improved_model.pt")
RESULTS = os.path.join(HERE, "step4b_masked_autoencoder_improved_results.json")
SEED_INDEX = 0                                  # 보고서는 시드 0 모델로 본인 캐릭터를 냈다
HIDDEN, BOTTLENECK = 512, 64                    # step4_basic_autoencoder.py와 같음
NEUTRAL = {"하이퍼_LUK", "하이퍼_상태 이상 내성", "하이퍼_일반 몬스터 공격 시 데미지 증가",
           "하이퍼_획득 경험치", "하이퍼_아케인포스"}      # step2와 같음: 점수에서만 뺀다
LOG = []

ITEM_NAMES = {"착용": "착용", "이벤트장비": "이벤트 장비", "스타포스": "스타포스",
              "잠재등급": "잠재 등급", "에디등급": "에디 등급",
              "잠재_무의미줄": "잠재 쓸모없는 줄", "에디_무의미줄": "에디 쓸모없는 줄"}


class AE2(nn.Module):
    """step4b_masked_autoencoder_improved.py의 AE2와 같은 구조 (입력 옆에 가림 표시 59개)"""

    def __init__(self, d, n_cells, use_ind=True):
        super().__init__()
        self.use_ind = use_ind
        d_in = d + (n_cells if use_ind else 0)
        self.encoder = nn.Sequential(nn.Linear(d_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, BOTTLENECK))
        self.decoder = nn.Sequential(nn.ReLU(), nn.Linear(BOTTLENECK, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, d))

    def forward(self, x, m):
        if self.use_ind:
            x = torch.cat([x, m], 1)
        return self.decoder(self.encoder(x))


def item_label(feature):
    """'하의|추옵_올스탯%' -> '추옵 올스탯%'"""
    head, _, k = feature.partition("|")
    if head == "헥사":
        return "코어 레벨"
    if head == "심볼":
        return "심볼 레벨"
    k = k or head
    return ITEM_NAMES.get(k, k.replace("_", " "))


def cell_label(group_name):
    """'장비:하의' -> '하의', '심볼:어센틱심볼 : 아르테리아' -> '어센틱 아르테리아'"""
    kind, _, rest = group_name.partition(":")
    if kind == "장비":
        return rest
    if kind == "심볼":
        return rest.replace("심볼 : ", " ").strip()
    if kind == "헥사":
        return rest
    return group_name


class Bundle:
    def __init__(self):
        d = np.load(APP_REF if os.path.exists(APP_REF) else STEP1)
        self.raw_cols = [str(c) for c in d["raw_cols"]]          # 특징 863개 (main_groups.json features 순서)
        self.cols = [str(c) for c in d["cols"]]                  # 남긴 특징 482개
        self.keep_idx = d["keep_idx"]
        self.mean, self.std = d["mean"].astype(np.float64), d["std"].astype(np.float64)
        self.feat_group = d["feat_group"]
        self.group_names = [str(g) for g in d["group_names"]]
        self.group_kinds = [str(k) for k in d["group_kinds"]]
        self.G = len(self.group_names)
        self.gidx = [np.where(self.feat_group == g)[0] for g in range(self.G)]
        self.sign = np.array([-1.0 if (c.endswith("|이벤트장비") or c.endswith("_무의미줄"))
                              else (0.0 if c in NEUTRAL else 1.0) for c in self.cols])

        ck = torch.load(MODEL, map_location="cpu", weights_only=False)
        if list(ck["cols"]) != self.cols:
            raise ValueError("모델 파일의 특징 목록이 app_ref.npz(또는 step1_data.npz)와 다릅니다.")
        self.net = AE2(int(ck["d"]), int(ck["n_cells"]), True)
        self.net.load_state_dict(ck["states"][SEED_INDEX])
        self.net.eval()
        s = ck["s"][SEED_INDEX]
        self.s = (s.numpy() if torch.is_tensor(s) else np.asarray(s)).astype(np.float64)
        LOG.append(f"모델: {os.path.basename(MODEL)} (시드 {SEED_INDEX}) · 특징 {len(self.cols)}개 · 칸 {self.G}개")

    def standardize(self, raw):
        """원래 값 863개 -> 모델 입력 482개 (1단계와 같은 기준)"""
        return (np.asarray(raw, np.float64)[self.keep_idx] - self.mean) / self.std

    @torch.no_grad()
    def expect(self, X, on_cell=None):
        """칸마다 그 칸만 가리고(0) 가림 표시 1 -> 그 칸의 기대값 (표준화 단위)"""
        E = np.empty_like(X)
        xt = torch.as_tensor(X, dtype=torch.float32)[None]
        for g, idx in enumerate(self.gidx):
            xm = xt.clone()
            xm[0, idx] = 0.0
            m = torch.zeros(1, self.G)
            m[0, g] = 1.0
            E[idx] = self.net(xm, m)[0, idx].double().numpy()
            if on_cell:
                on_cell(g, self.G, cell_label(self.group_names[g]))
        return E


def load():
    return Bundle()


def cell_scores(model, x, groups=None, on_cell=None):
    """x: 원래 값 863개 (main_groups.json features 순서). 칸 59개의 점수·가장 부족한 항목을 돌려준다."""
    x = np.asarray(x, np.float64)
    if len(x) != len(model.raw_cols):
        raise ValueError(f"특징 수가 다릅니다: {len(x)} (기대 {len(model.raw_cols)})")
    X = model.standardize(x)
    E = model.expect(X, on_cell)
    gap = (E - X) / model.s * model.sign
    gap[model.sign == 0] = -np.inf
    out = []
    for g, idx in enumerate(model.gidx):
        j = idx[np.argmax(gap[idx])]
        out.append(dict(name=model.group_names[g], label=cell_label(model.group_names[g]),
                        kind=model.group_kinds[g], score=float(gap[j]), feature=model.cols[j],
                        item=item_label(model.cols[j]),
                        expected=float(E[j] * model.std[j] + model.mean[j]),
                        actual=float(X[j] * model.std[j] + model.mean[j])))
    return out


if __name__ == "__main__":
    if (sys.argv[1:] or [""])[0] != "check":
        print(__doc__)
        sys.exit()
    m = load()
    print("\n".join(LOG))
    ref = json.load(open(RESULTS, encoding="utf-8")).get("mine", {}) if os.path.exists(RESULTS) else {}
    if not os.path.exists(STEP1):
        print("step1_data.npz가 없어 본인 캐릭터 확인은 건너뜁니다 (모델은 정상적으로 불러왔습니다).")
        sys.exit()
    d = np.load(STEP1)
    raw = d["raw"].astype(np.float64)
    for r in np.where(d["mine"] == 1)[0]:
        nm = str(d["name"][r])
        res = sorted(cell_scores(m, raw[r]), key=lambda t: -t["score"])[:5]
        print(f"\n{nm} 부족한 칸 상위 5개 (지금 계산)")
        for i, t in enumerate(res, 1):
            print(f"  {i}. {t['name']:<20s} 점수 {t['score']:5.2f}   {t['item']}: 기대 {t['expected']:.1f} -> 실제 {t['actual']:.1f}")
        if nm in ref:
            want = ref[nm]["final"]
            same = all(a["name"] == b[0] and abs(a["score"] - b[1]) < 1e-3 for a, b in zip(res, want))
            print("보고서:   " + " / ".join(f"{g.split(':')[-1]} {s:.2f}" for g, s, *_ in want))
            print("-> 보고서와 같음: 연결 성공" if same else "-> 보고서와 다름: 이 출력 전체를 Claude에게 보내 주세요")

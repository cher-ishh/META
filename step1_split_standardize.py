"""
1단계: 모델 입력 준비 (데이터 나누기 + 빈 특징 빼기 + 표준화)

  python step1_split_standardize.py
  (main_features.csv, main_groups.json 과 같은 폴더에서 실행)

하는 일
  ① 데이터 나누기: 서버_닉네임으로 계산한 고정 번호로 학습 70 / 검증 15 / 테스트 15. 본인 캐릭터는 항상 테스트
     - 학습: 모델이 배우는 데이터 / 검증: 설정을 고르는 데이터 / 테스트: 마지막에 한 번만 쓰는 데이터
     - 번호로 나누므로 언제 실행해도 같은 캐릭터는 같은 쪽으로 간다
  ② 빈 특징 빼기: 학습 데이터에서 값이 있는 캐릭터가 1% 미만인 특징, 학습 데이터 전원이 같은 값인 특징
     - 배울 정보가 없고, 같은 값만 있으면 표준편차가 0이라 표준화(나누기)를 할 수 없다
     - 기준은 학습 데이터로만 계산한다 (검증·테스트를 미리 보지 않기 위해)
     - 특징이 하나도 안 남은 칸은 칸째로 빠진다
  ③ 표준화: (값 - 학습 평균) / 학습 표준편차
     - 단위가 다른 특징(유니온 레벨 9,000대 vs 잠재 등급 1~4)을 같은 크기로 맞춘다
     - 평균이 0이 되므로, 나중에 '칸을 가린다 = 0으로 채운다 = 평균값으로 채운다'가 된다
  ④ 전투력·레벨은 입력에서 빼고 따로 보관한다
     - 전투력에는 약한 부위가 이미 반영돼 있어 넣으면 약점이 가려진다 (정보 누설)
     - 2단계에서 '같은 전투력대 비교'에 쓰므로 보관은 한다

결과
  step1_data.npz     정리된 데이터 (2단계 이후 코드가 읽는다)
  step1_report.txt   확인용 보고서 (나눈 인원, 남은 특징·칸 수, 뺀 특징 목록, 표준화 확인)
"""
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

FEATURES = "main_features.csv"
GROUPS = "main_groups.json"
MIN_NONZERO = 0.01                       # 값이 있는 캐릭터가 이 비율 미만이면 뺀다
SPLIT = (70, 85)                         # 번호 0~69 학습, 70~84 검증, 85~99 테스트


def split_of(world, name, mine):
    if mine:
        return "test"
    b = int(hashlib.md5(f"{world}_{name}".encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if b < SPLIT[0] else ("val" if b < SPLIT[1] else "test")


def main():
    df = pd.read_csv(FEATURES, encoding="utf-8-sig")
    with open(GROUPS, encoding="utf-8") as f:
        meta = json.load(f)
    raw_cols = meta["features"]
    raw = df[raw_cols].to_numpy(dtype=np.float64)
    mine = df["mine"].astype(int).to_numpy()

    # ① 데이터 나누기
    split = np.array([split_of(w, n, m) for w, n, m in zip(df["world"], df["name"], mine)])
    tr = split == "train"

    # ② 빈 특징 빼기 (학습 데이터 기준)
    nonzero = (raw[tr] != 0).mean(0)
    std_tr = raw[tr].std(0)
    rare = nonzero < MIN_NONZERO
    const = (~rare) & (std_tr == 0)
    keep = ~rare & ~const
    keep_idx = np.where(keep)[0]
    cols = [raw_cols[i] for i in keep_idx]

    # 칸: 남은 특징이 하나도 없으면 칸째로 뺀다
    col_pos = {c: j for j, c in enumerate(cols)}
    group_names, group_kinds, dropped_groups = [], [], []
    feat_group = np.full(len(cols), -1, dtype=int)
    raw_group = np.full(len(raw_cols), -1, dtype=int)
    raw_pos = {c: i for i, c in enumerate(raw_cols)}
    for g in meta["groups"]:
        kept = [col_pos[c] for c in g["cols"] if c in col_pos]
        if not kept:
            dropped_groups.append(g["name"])
            continue
        gid = len(group_names)
        group_names.append(g["name"])
        group_kinds.append(g["kind"])
        feat_group[kept] = gid
        raw_group[[raw_pos[c] for c in g["cols"]]] = gid
    assert (feat_group >= 0).all()

    # ③ 표준화 (학습 데이터의 평균·표준편차)
    mean = raw[tr][:, keep_idx].mean(0)
    std = raw[tr][:, keep_idx].std(0)
    X = (raw[:, keep_idx] - mean) / std

    # ④ 전투력·레벨은 입력(X)에 넣지 않고 따로 저장
    np.savez_compressed(
        "step1_data.npz",
        X=X.astype(np.float32),                         # 모델 입력 (표준화, 전원)
        raw=raw.astype(np.float32),                     # 원래 값 (2단계 약점 만들기용, 특징 863개 전부)
        raw_cols=np.array(raw_cols), cols=np.array(cols), keep_idx=keep_idx,
        mean=mean, std=std,
        feat_group=feat_group, raw_group=raw_group,
        group_names=np.array(group_names), group_kinds=np.array(group_kinds),
        split=split, cp=df["cp"].to_numpy(np.float64), level=df["level"].to_numpy(np.int64),
        world=np.array(df["world"].astype(str).tolist()), name=np.array(df["name"].astype(str).tolist()),
        mine=mine,
    )

    # ---------- 확인용 보고서 ----------
    out = []
    p = out.append
    n = Counter(split)
    p("[1단계] 모델 입력 준비")
    p(f"\n① 데이터 나누기: 전체 {len(df)}명 -> 학습 {n['train']} / 검증 {n['val']} / 테스트 {n['test']}")
    for i in np.where(mine == 1)[0]:
        p(f"   본인 캐릭터 {df['name'][i]}: {split[i]}")
    p("   전투력 분포 (나눈 쪽마다 비슷해야 함)")
    edges = [0.5e8, 1e8, 1.5e8, 2e8, 2.5e8, np.inf]
    labels = ["0.5~1억", "1~1.5억", "1.5~2억", "2~2.5억", "2.5억+"]
    band = np.digitize(df["cp"].to_numpy(), edges[1:-1])
    p("   " + " " * 8 + "".join(f"{lb:>10s}" for lb in labels))
    for s in ("train", "val", "test"):
        m = split == s
        p(f"   {s:<8s}" + "".join(f"{(band[m] == k).mean():10.1%}" for k in range(5)))

    p(f"\n② 특징: {len(raw_cols)}개 -> {len(cols)}개")
    p(f"   값이 있는 캐릭터 {MIN_NONZERO:.0%} 미만이라 뺀 특징: {rare.sum()}개")
    p(f"   학습 데이터 전원이 같은 값이라 뺀 특징: {const.sum()}개 {[raw_cols[i] for i in np.where(const)[0]]}")
    p(f"   칸: {len(meta['groups'])}개 -> {len(group_names)}개 (빠진 칸: {dropped_groups})")
    p("   칸별 남은 특징 수")
    for gid, gname in enumerate(group_names):
        total = sum(1 for g in meta["groups"] if g["name"] == gname for _ in g["cols"])
        p(f"     {gname:<40s} {int((feat_group == gid).sum()):3d} / {total}")

    Xtr = X[tr]
    p("\n③ 표준화 확인 (학습 데이터에서 평균 0, 표준편차 1이어야 함)")
    p(f"   평균의 절댓값 최대 {np.abs(Xtr.mean(0)).max():.2e} / 표준편차 범위 {Xtr.std(0).min():.3f} ~ {Xtr.std(0).max():.3f}")
    p(f"   검증·테스트의 값 범위: {X[~tr].min():.1f} ~ {X[~tr].max():.1f} (학습 기준이라 0·1에서 조금 벗어날 수 있음)")

    p(f"\n④ 입력에서 뺀 값: 전투력(cp), 레벨 -> step1_data.npz 안에 따로 보관")

    p("\n[부록] 뺀 특징 전체 목록")
    for i in np.where(rare | const)[0]:
        why = "전원 같은 값" if const[i] else f"값 있는 비율 {nonzero[i]:.2%}"
        p(f"   {raw_cols[i]:<45s} {why}")

    with open("step1_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out[:40]))
    print("...\n-> step1_data.npz, step1_report.txt")


if __name__ == "__main__":
    main()
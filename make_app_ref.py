"""
시연 앱용 공개 참고 파일 만들기 (내 PC에서 한 번만 실행)

  python make_app_ref.py

읽는 것 (비공개, 저장소에 안 올림)
  step1_data.npz      특징 목록 · 학습 평균 · 학습 표준편차
  main_features.csv   레테 8,873명의 전투력과 특징 (닉네임 포함)

만드는 것 (공개해도 되는 것만)
  app_ref.npz
    - 특징 목록, 남긴 특징 482개의 위치, 학습 평균·표준편차, 칸 정보 (모델 입력을 만드는 데 필요)
    - 8,873명의 전투력과 스펙 요약 4개(평균 스타포스, 헥사 합, 심볼 합, 유니온 레벨)
      -> 순서를 섞어 저장하고, 닉네임·월드·ocid는 넣지 않는다.

app.py는 이 파일로 '상위 몇 %'와 '전투력이 비슷한 레테 평균'을 계산한다.
"""
import json

import numpy as np
import pandas as pd

import preprocess

STEP1 = "step1_data.npz"
FEATURES = "main_features.csv"
GROUPS = "main_groups.json"
OUT = "app_ref.npz"
KEEP = ["raw_cols", "cols", "keep_idx", "mean", "std", "feat_group", "group_names", "group_kinds"]


def spec_summary(x, feats):
    """app.py의 spec_summary와 같은 계산"""
    v = dict(zip(feats, x))
    worn = sum(v.get(f"{s}|착용", 0) for s in preprocess.SLOTS)
    sf = sum(v.get(f"{s}|스타포스", 0) for s in preprocess.SLOTS) / max(1.0, worn)
    hexa = sum(val for k, val in v.items() if k.startswith("헥사|"))
    sym = sum(val for k, val in v.items() if k.startswith("심볼|"))
    return {"sf": sf, "hexa": hexa, "sym": sym, "union": v.get("유니온_레벨", 0)}


def main():
    d = np.load(STEP1)
    feats = json.load(open(GROUPS, encoding="utf-8"))["features"]
    df = pd.read_csv(FEATURES, encoding="utf-8-sig")

    rows = [spec_summary(r, feats) for r in df[feats].to_numpy(dtype=float)]
    ref = pd.DataFrame(rows)
    ref.insert(0, "cp", df["cp"].astype(float).to_numpy())
    ref = ref.sample(frac=1.0, random_state=0).reset_index(drop=True)   # 원래 순서를 섞는다

    out = {k: d[k] for k in KEEP}
    out.update({f"ref_{c}": ref[c].to_numpy(dtype=np.float64) for c in ref.columns})
    np.savez_compressed(OUT, **out)

    print(f"{OUT} 저장 · 캐릭터 {len(ref):,}명 · 특징 {len(d['raw_cols'])}개 -> 남긴 특징 {len(d['cols'])}개")
    print("들어 있는 항목: " + ", ".join(out))


if __name__ == "__main__":
    main()

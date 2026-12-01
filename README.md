# META — MapleStory Evolution & Trend Analysis

심층학습 개인 프로젝트 · 20231305 강고은

시연 영상: [구글 드라이브에서 보기](https://drive.google.com/file/d/1jRyUDDTe5_RZpaEFLc5OJEpIuW9rfCK5/view?usp=sharing)

닉네임을 넣으면 비슷한 캐릭터와 비교해서 **내 캐릭터가 어디가 부족한지** 알려 주는 프로젝트입니다.
메이플스토리 레테(Lv.280 이상) 8,873명의 현재 스펙을 칸 59개, 특징 482개로 나타내고,
칸 하나를 가린 뒤 나머지 칸으로 그 칸의 기대값을 예측해 "기대값 − 실제 값 = 부족한 정도"를 구합니다.

딥러닝이 정말 필요한지 확인하려고 **가리기 유무 × 선형/비선형**의 2×2로 비교했습니다.

| 검증 · 약점 1개를 3위 안에 짚은 비율 | 가리기 없음 | 가리기 있음 |
|---|---|---|
| 선형 | PCA 22.7% | 선형 회귀 37.8% |
| 비선형 (딥러닝) | 기본 오토인코더 24.2% | 마스킹 오토인코더 35.4% |

결론: 성능을 올린 것은 가리기(+11~15%p)였고, 지금 입력에서는 딥러닝이 선형 회귀보다 2.4%p 낮았습니다.

## 실행 순서

`config.py`(넥슨 OPEN API 키, `API_KEY`와 `BASE`)가 같은 폴더에 있어야 합니다. 이 파일은 저장소에 올리지 않았습니다.

```
python collect.py pool          # 랭킹에서 후보 2만 명 뽑기
python collect.py run           # 캐릭터별 스펙 수집 (원본 그대로 저장)
python collect.py build
python preprocess.py main       # 원본 -> 칸 59개 · 특징 표
python step1_split_standardize.py
python step2_weakness_evaluation.py
python step3_pca.py
python step3_linear_regression.py
python step4_basic_autoencoder.py
python step4_masked_autoencoder.py
python step4b_masked_autoencoder_improved.py
python step5_learning_curve.py
```

모든 스크립트는 같은 폴더의 파일을 이름으로 읽고 씁니다. 다시 실행하면 보고서와 그림도 실행한 폴더에 생기며,
이 저장소에서는 보기 쉽게 `reports/`, `figures/`로 옮겨 두었습니다.

## 시연 앱

닉네임을 넣으면 넥슨 OPEN API로 지금 스펙을 불러와 칸 59개로 바꾸고, 최종 모델(마스킹 오토인코더)로
칸마다 기대값을 계산해 **부족한 부위 TOP 5**와 장비창 지도를 보여 줍니다.

```
pip install streamlit torch numpy pandas requests
copy config_example.py config.py      # config.py에 본인 넥슨 OPEN API 키를 넣는다
python -m streamlit run app.py
```

- 학습 데이터가 레테 Lv.280 이상이라, 다른 직업이나 낮은 레벨은 결과가 의미 없습니다.
- 화면의 스펙은 조회하는 순간 기준이고, 비교 대상(8,873명)은 2026년 11월 13~19일 수집 데이터입니다.
  그래서 같은 캐릭터라도 `reports/`의 점수와 소수점 단위로 다를 수 있습니다.
- `app_ref.npz`에는 닉네임 없이 특징 목록·표준화 기준과 8,873명의 전투력·스펙 요약만 들어 있습니다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `collect.py` | 넥슨 OPEN API로 레테 후보 추출·스펙 수집. 주간 최대 전투력 날짜의 보스 프리셋 기준, 전투력 5천만 미만·사냥 프리셋·4주간 성장 없는 캐릭터 제외 |
| `inspect_data.py` | 수집 결과 점검 (단계별 탈락 사유, 보스 프리셋 판별 확인) |
| `preprocess.py` | 수집 원본을 캐릭터 × 특징 표로 변환. 장비 25칸, 헥사·심볼은 코어·심볼마다 1칸, 나머지는 묶음 1칸 |
| `main_groups.json` | 칸(가리기 단위)과 특징 목록 |
| `step1_split_standardize.py` | 학습 70 / 검증 15 / 테스트 15 나누기, 값이 거의 없는 특징 빼기(863 → 482개), 학습 데이터 기준 표준화. 전투력은 입력에서 제외 |
| `step2_weakness_evaluation.py` | 평가 시험지 만들기: 검증 캐릭터의 한 칸을 같은 전투력대 하위 10%의 실제 값으로 바꾸고, 모델이 그 칸을 3위 안에 짚는지 채점 |
| `step3_pca.py` | 선형 · 가리기 없음: PCA 64차원 압축 후 복원 |
| `step3_linear_regression.py` | 선형 · 가리기 있음: 칸마다 나머지 칸으로 예측하는 릿지 회귀 |
| `step4_basic_autoencoder.py` | 비선형 · 가리기 없음: 482 → 512 → 64 → 512 → 482 오토인코더 |
| `step4_masked_autoencoder.py` | 비선형 · 가리기 있음: 학습 때 칸의 15%를 가리고 맞히는 마스킹 오토인코더 |
| `step4b_masked_autoencoder_improved.py` | 마스킹 오토인코더 보완: 칸마다 손실 비중 균등(A), 가림 표시 입력(B), 가리는 비율 선택(C). **최종 모델** |
| `step5_learning_curve.py` | 학습 인원 1,000 / 2,000 / 4,000 / 6,301명에서 선형 회귀와 최종 모델 비교 |
| `reports/` | 단계별 보고서 (사람이 읽는 결과). `main_preprocess_report.txt`, `step1_report.txt` ~ `step5_learning_curve_report.txt` |
| `*_results.json` | 단계별 채점 숫자와 학습 기록 (다음 단계가 읽음) |
| `*_model.pt`, `*_model.npz` | 학습된 모델, 오토인코더는 시드 3개 (다음 단계가 읽음) |
| `figures/` | 학습 곡선 그림 4개 |
| `app.py` | 시연 앱 (Streamlit): 조회 → 특징 변환 → 칸별 부족 점수 → 결과 화면 |
| `ui.py` | 시연 앱 화면 구성 (캐릭터 카드, 부족한 부위 TOP 5, 장비창 지도) |
| `model_adapter.py` | 최종 모델을 불러와 칸을 하나씩 가리고 기대값·부족 점수 계산 (step4b 보고서와 같은 방식) |
| `app_ref.npz` | 시연 앱 참고 데이터: 특징 목록·표준화 기준, 8,873명의 전투력과 스펙 요약 (닉네임 없음, 순서 섞음) |
| `make_app_ref.py` | 비공개 데이터(`step1_data.npz`, `main_features.csv`)에서 `app_ref.npz`를 만드는 스크립트 |
| `config_example.py` | `config.py` 예시 (API 키 자리) |

## 저장소에 올리지 않은 파일

| 파일 | 이유 |
|---|---|
| `config.py` | 넥슨 OPEN API 키 (`config_example.py`를 복사해 만듦) |
| `*.csv`, `data_main/`, `data_snap/` | 다른 플레이어 닉네임이 들어 있고 용량이 큼 |
| `step1_data.npz`, `step2_weakness.npz` | 캐릭터별 데이터(닉네임 포함) |
| `inspect_report.txt` | 점검 예시로 다른 플레이어 닉네임이 적혀 있음 |

# Week 18 · Thunderbird 1층 개발셋 평가

LogPress A3, StreamingLLM, SnapKV가 같은 입력과 제거율에서 어떤 Alert 줄을 남기는지 비교한다. 실제 장애 원인 분석 정확도나 물리적인 KV 압축 후 추론 성능은 여기서 평가하지 않는다.

- [세 방법의 맥 실행 결과](RESULTS.md)와 [라인 ID 상세](lines.csv)는 전체 실행이 성공하면 생성된다.
- [모델 없이 재계산한 두 방법](offline/RESULTS.md) · [기존 Week16 단일 청크 대조](REFERENCE.md)
- [실험 코드](experiment.py) · [SnapKV](snap.py) · [Q/K 계산](qk.py) · [입력 준비](prepare.py) · [분할표](plan.csv)

## 데이터와 채점

[LogHub Thunderbird](https://github.com/logpai/loghub)의 기존 개발용 6시간창에서 창별 중앙 행부터 32,768토큰 이내에 들어가는 완전한 줄을 순서대로 담았다. 시간창 314370의 Alert는 0개여서 창별 보존율은 N/A다. 314927은 예비 대조 전용이며 reserved 3개는 평가하지 않는다. 이미 가중치 검토에 사용한 표본이므로 독립적인 최종 평가로 해석하지 않는다.

각 청크에서 제거율 c가 50, 70, 90일 때 예산은 floor(N × (100 − c) / 100)이다. 본문에서 라벨을 제거하고 Qwen2.5-7B-Instruct 토크나이저로 매핑한다. 창별 입력과 토큰 ID 해시, 특징, 평가 라벨, 기존 A3 선택 결과를 검증한다.

|방법|선택 정책|
|---|---|
|LogPress A3|0.5 × Structure + 0.5 × Identifier + 0.2 × Position_front + 0.2 × Anchor_distance. 동일 점수는 SHA-256(0과 라인 ID를 콜론으로 연결) 순서다. 전체 줄이 예산을 초과하면 건너뛴다.|
|StreamingLLM|처음 4토큰을 남기고 남은 예산은 끝에서 채운다. 모든 Layer와 Head에서 선택이 같으므로 줄별 교집합을 직접 계산한다.|
|SnapKV|Week16 구현을 따른다. 각 Layer에서 마지막 64개 Query의 FP32 causal 확률을 평균하고 이전 Key에 폭 5 평균 풀링을 적용한다. GQA 그룹별 평균 상위 토큰과 최근 64토큰을 남긴다.|

1. 기존 Week16 보존율은 선택 Alert 수 합 / Alert 수 합이다. A3는 실제로 선택한 전체 줄을 사용한다. 베이스라인은 Layer·KV Head별 토큰 생존 비율을 평균해 상위 floor(줄 수 × 유지율)줄을 선택한다. 동점은 앞줄 우선이다. 일부 토큰만 남은 줄도 선택될 수 있다.
2. 공통 보조 지표는 Alert 한 줄의 토큰 생존 비율을 Layer·KV Head에 걸쳐 평균하고 전체 Alert 줄에 동일 가중치를 준다. A3는 줄마다 0 또는 1이다. 예산과 실제 선택량은 lines.csv의 budget과 used에 있다.
3. 중간 위치는 원본 노드별 1시간 내 상대 위치 0.25~0.75다. 비ERROR는 기존 키워드 판정에서 ERROR가 아닌 Alert다. 라인 ID는 window와 함께 해석한다.

## 재현 방법

저장소 루트에서 기존 Week16의 맥 가상환경을 사용한다. Qwen 가중치가 로컬에 있어야 한다. SDPA FP16, Prefill 최대 128, Q/K 블록 16, 마지막 호출 64토큰 이상이다. 실행 버전은 run.json에 남긴다. 기존 TB_repeat/windows.zip을 Downloads에서 찾으며 다른 위치라면 TB_WINDOWS 환경변수를 지정한다. 창 파일이 없다면 TB_RAW로 원본을 지정할 수 있다. --download는 원본도 찾지 못할 때 LogHub 압축본을 받는다.

```bash
.venv/bin/python part_C/week18/reference.py
.venv/bin/python part_C/week18/experiment.py --offline
caffeinate -i .venv/bin/python part_C/week18/experiment.py --download
```

dev.json은 Thunderbird_dev_results.zip에서 추린 입력 해시, 라인 ID, 토큰 비용, A3 신호 4개, Alert·비ERROR·중간 위치 표시, 검증용 A3 ID다. 원문, 모델 가중치, 원본 ZIP, 캐시는 게시하지 않는다. 기본 실행은 Week16 및 part_C/src로 특징을 다시 만들고 dev.json과 일치해야 계속된다. 캐시는 ~/Library/Caches/LogPress-W18에 청크별로 저장한다. 중단하면 같은 명령으로 완료된 창을 재사용할 수 있다.

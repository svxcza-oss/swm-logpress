# Week16 재현 안내

기존 저장소 루트에서 실행. 아래 `W`는 스냅샷 폴더, `R`은 새 결과 폴더다. 기록된 결과를 덮어쓰지 않는다. 기존 `.venv`와 모델 및 원본 데이터, 위치 CSV가 필요하다.

```bash
cd ~/projects/swm-logpress
source .venv/bin/activate
W=part_C/week16
R=$(mktemp -d "$HOME/projects/logpress-week16-replay.XXXXXX")
python -m pytest "$W/test" -q
```

## LogPress: 새 실행 (필요할 때만)

원본 chunk와 metadata 경로는 기존 저장소 기준이다. 수집한 위치 CSV가 있으면 `--positions-csv`로 지정하고, 없으면 기존 Week14 `output/prepared` 또는 Part C `src/output`에 있는 원본 위치 CSV를 사용한다. 3회 모델 실행이 필요하므로 단순 결과 확인 목적이면 실행하지 않는다.

```bash
POS="$W/output/window_314927_positions.csv"
if [ ! -f "$POS" ]; then
  POS=part_C/week14/output/prepared/chunk13/window_314927_positions.csv
fi
if [ ! -f "$POS" ]; then
  POS=part_C/src/output/week6_314927/window_314927_positions.csv
fi
for ratio in 0.5 0.3 0.1; do
  python "$W/run_real_kv_blockwise.py" \
    --model Qwen/Qwen2.5-7B-Instruct --device mps \
    --subchunk-path Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt \
    --positions-csv "$POS" --max-tokens 32768 --policy A4_plus_attention --keep-ratio "$ratio" \
    --prefill-step 128 --block-size 32 --query-limit 512 \
    --output "$R/logpress_keep_${ratio}.json"
done
```

## 기존 결과 재평가 (GPU 모델 실행 불필요)

```bash
for name in 7b_fp16_32k 7b_fp16_32k_c70 7b_fp16_32k_c90; do
  python "$W/summarize_32k_result.py" \
    --result "$W/output/${name}.json" \
    --labels "$W/output/chunk13_alert_labels.csv" \
    --output-md "$R/${name}_metrics.md"
done
python "$W/diagnose_attention.py" analyze \
  --snapshot "$W/output/chunk13_features.json" \
  --labels "$W/output/chunk13_alert_labels.csv" \
  --reference "$W/output/7b_fp16_32k.json" \
    "$W/output/7b_fp16_32k_c70.json" "$W/output/7b_fp16_32k_c90.json" \
  --out "$R/attention_diagnostics"
```

## Part D Baseline V2

기존 V2는 스크립트 위치의 `Part_A/week11/common` 평가기와 원본 저장소 `part_C/week14/data_bridge.py`를 읽으며, 결과를 원본 Git 저장소 밖에만 저장하도록 작성되었다. 원래 실험 구조를 보존한다. 아래 명령은 새 독립 폴더를 만들고 검증한 코드를 복사한다. V1은 실패 기록용이다.

```bash
REPO="$PWD"
EXP=$(mktemp -d "$HOME/projects/logpress-baseline-replay.XXXXXX")
git archive HEAD Part_A/week11 | tar -x -C "$EXP"
cp "$W/baseline/run_partd_baselines_mps_v2.py" "$EXP/"
cd "$EXP"
"$REPO/.venv/bin/python" run_partd_baselines_mps_v2.py --self-test
```

기존 점수 캐시가 있다면 먼저 재사용하는 편이 효율적이다. 원래 맥북의 캐시 경로를 사용하며, 다른 장비에서는 파일을 별도로 전달받아야 한다. 신뢰할 수 있는 자신의 점수 파일만 사용한다. 캐시 재사용에서도 tokenizer는 필요하다.

```bash
"$REPO/.venv/bin/python" run_partd_baselines_mps_v2.py \
  --repo "$REPO" \
  --input "$REPO/Part_A/week6/thunderbird/chunks/window_314927_chunk13.txt" \
  --labels "$REPO/part_C/week16/output/chunk13_alert_labels.csv" \
  --reuse-scores "$HOME/projects/logpress-baseline-mps.MAN2Uf/output/partd_baseline_32k_v2.scores.pt" \
  --output output/replayed_baselines.json
```

새로 전체 Query 계산을 수행하려면 위 `--reuse-scores` 행을 제거하고 `--prefill-step 128 --block-size 16 --empty-cache-every 1`을 추가한다. 장치 기본값은 MPS. 이는 물리적 KV 압축·decode 실험이 아니라 기존 Week11 라인 투영 방식의 예비 보존율 평가다.

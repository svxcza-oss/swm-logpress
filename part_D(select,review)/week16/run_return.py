"""
케이스 청크 파이프라인 러너 (날짜 지원 버전).
- 기존 week17 스크립트는 '복사본'에서만 수정 (원본 보존)
- 복사본 수정: ① common.py DAY+TIMES  ② 01_split/build_full inject_type
- 01_split → 02_pack → 03_make_labels → build_full
- 출력은 새 OUT 폴더에만.

실행:  /opt/anaconda3/envs/kvpress_final/bin/python run_return.py

★★★ config만 바꾸면 됨 ★★★
"""
# --- 고정 (한 번만) ---
REPO       = "/Users/mac/무제 폴더/swm-logpress"   # ← run_return 되던 그 REPO 값 그대로
NEZHA_DATA = "/Users/mac/Desktop/네자데이터"        # fault_list + log/ 폴더

# --- 케이스별 (매번) ---
CASE_DATE    = "2022-08-23"
CASE_SERVICE = "productcatalogservice"
CASE_TIME    = "15:04:28"
CASE_TYPE    = "exception"
CAND         = "/Users/mac/무제 폴더/swm-logpress/part_D(select,review)/week16/output/2022-08-23_150428_productcatalogservice_exception_candidates.json"
OUT          = "/Users/mac/nezha_out_pc_exc_0823"
# =======================================================

import os, sys, re, json, shutil, tempfile, subprocess

PY = sys.executable
scripts_src = os.path.join(REPO, "Part_B/week17/scripts")

if not os.path.isdir(scripts_src):
    sys.exit(f"[중단] 스크립트 폴더 없음: {scripts_src}\nREPO 경로 확인.")
if os.path.exists(OUT):
    sys.exit(f"[중단] 출력 폴더 이미 있음: {OUT}\n새 OUT 경로 쓰거나 지우세요.")
if not os.path.exists(CAND):
    sys.exit(f"[중단] 후보 JSON 없음: {CAND}\nbuild_candidates 먼저.")

work = tempfile.mkdtemp(prefix="return_run_")
print("작업 폴더(임시):", work)

# 1) 스크립트 복사
for fn in os.listdir(scripts_src):
    if fn.endswith(".py"):
        shutil.copy(os.path.join(scripts_src, fn), os.path.join(work, fn))

# 2) common.py: DAY + TIMES 교체
cp = os.path.join(work, "common.py")
s = open(cp, encoding="utf-8").read()
s = re.sub(r'DAY\s*=\s*"[^"]*"', f'DAY = "{CASE_DATE}"', s)
s = re.sub(r"TIMES\s*=\s*\{[^}]*\}", f'TIMES = {{"{CASE_SERVICE}": "{CASE_TIME}"}}', s)
open(cp, "w", encoding="utf-8").write(s)

# 2ب) 01_split + build_full: inject_type 교체
for fn in ["01_split_traces.py", "build_full.py"]:
    p = os.path.join(work, fn)
    s = open(p, encoding="utf-8").read()
    s = s.replace('inject_type"] == "exception"', f'inject_type"] == "{CASE_TYPE}"')
    s = s.replace("inject_type'] == 'exception'", f"inject_type'] == '{CASE_TYPE}'")
    s = s.replace("inject_type']=='exception'", f"inject_type']=='{CASE_TYPE}'")
    open(p, "w", encoding="utf-8").write(s)

# 3) Nezha 구조 (해당 날짜로 심볼릭 링크)
nezha = os.path.join(work, "nezha")
os.makedirs(os.path.join(nezha, "rca_data"), exist_ok=True)
link = os.path.join(nezha, "rca_data", CASE_DATE)
if not os.path.exists(link):
    os.symlink(NEZHA_DATA, link)

# 4) 후보 JSON → dataset
ds = os.path.join(work, "dataset.json")
case_obj = json.load(open(CAND, encoding="utf-8"))
json.dump({"incidents": [case_obj]}, open(ds, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# 5) 실행
chunks = os.path.join(OUT, "chunks_work")
full = os.path.join(OUT, "full")

def run(args):
    print("\n>>>", " ".join(os.path.basename(a) for a in args))
    subprocess.run([PY] + args, cwd=work, check=True)

try:
    run(["01_split_traces.py", "--case", "all", "--nezha", nezha, "--output", chunks])
    run(["02_pack_chunks.py",  "--case", "all", "--output", chunks])
    run(["03_make_labels.py",  "--case", "all", "--output", chunks, "--candidates", ds])
    run(["build_full.py", "--nezha", nezha, "--candidates", ds, "--output", full])
except subprocess.CalledProcessError as e:
    sys.exit(f"\n[실패] 멈춤 (코드 {e.returncode}). 출력 복사해서 보내주세요.")

print("\n✅ 완료!")
print("  32K 청크:", os.path.join(chunks, "all", "03_labels"))
print("  full:    ", full)

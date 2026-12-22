"""
정제 결과를 git 배포용으로 재정리한다.
- 사건 이름 frontend -> frontend_return (서비스명만으로 구별 금지 규칙)
- week17과 같은 상대 구조로 복사
- full/SHA256SUMS 재계산 (경로가 바뀌므로)
- 원본 CSV·tmp·캐시는 애초에 안 들어감
- 맨 끝에 '올릴 파일 목록' 출력

실행:  python3 repackage.py
"""
OUT        = "/Users/mac/nezha_return_out"   # run_return.py의 OUT
DEPLOY     = "/Users/mac/nezha_return_out/deploy"   # 정리된 결과가 여기 생김
OLD_NAME   = "frontend"           # 파이프라인이 쓴 사건 폴더명
NEW_NAME   = "frontend_return"    # 고유 이름
CAND_JSON  = "/Users/mac/무제 폴더/swm-logpress/part_D(select,review)/week16/output/2022-08-22_040207_frontend_return_candidates.json"
# ================================================

import os, csv, json, shutil, hashlib, sys
from pathlib import Path

src = Path(OUT)
dep = Path(DEPLOY)
chunks_src = src / "chunks_work" / "all"
full_src = src / "full"

if not chunks_src.exists() or not full_src.exists():
    sys.exit(f"[중단] 출력이 없음. OUT 경로 확인: {OUT}")
if dep.exists():
    sys.exit(f"[중단] DEPLOY 폴더가 이미 있음: {dep}\n지우거나 다른 경로를 쓰세요.")

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding="utf8", newline="") as f: return list(csv.DictReader(f))
def write_csv(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

# 1) 32K 청크·라벨 복사 (이름 교체)
(dep / "chunks32k/02_chunks" / NEW_NAME).mkdir(parents=True)
for f in (chunks_src / "02_chunks" / OLD_NAME).iterdir():
    shutil.copy(f, dep / "chunks32k/02_chunks" / NEW_NAME / f.name)
(dep / "chunks32k/03_labels" / NEW_NAME).mkdir(parents=True)
for f in (chunks_src / "03_labels" / OLD_NAME).iterdir():
    shutil.copy(f, dep / "chunks32k/03_labels" / NEW_NAME / f.name)

# 32K manifest: incident·경로 이름 교체
man = rows(chunks_src / "03_labels" / "manifest.csv")
for r in man:
    r["incident"] = NEW_NAME
    r["input"] = r["input"].replace(f"/{OLD_NAME}/", f"/{NEW_NAME}/")
    r["proxy"] = r["proxy"].replace(f"/{OLD_NAME}/", f"/{NEW_NAME}/")
write_csv(dep / "chunks32k/03_labels/manifest.csv", man)

# 2) full 복사 (이름 교체)
(dep / "full" / NEW_NAME).mkdir(parents=True)
for f in (full_src / OLD_NAME).iterdir():
    shutil.copy(f, dep / "full" / NEW_NAME / f.name)
fman = rows(full_src / "manifest.csv")
for r in fman:
    r["incident"] = NEW_NAME
    r["input"] = r["input"].replace(f"{OLD_NAME}/", f"{NEW_NAME}/")
    r["proxy"] = r["proxy"].replace(f"{OLD_NAME}/", f"{NEW_NAME}/")
write_csv(dep / "full/manifest.csv", fman)
shutil.copy(full_src / "tokenizer_info.json", dep / "full/tokenizer_info.json")

# full/SHA256SUMS 재계산 (경로 바뀜)
sums = []
for p in sorted((dep / "full").rglob("*")):
    if p.is_file() and p.name != "SHA256SUMS":
        sums.append(f"{digest(p)}  {p.relative_to(dep / 'full')}")
(dep / "full/SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf8")

# 3) 후보 JSON (유형 맞는 이름으로)
if os.path.exists(CAND_JSON):
    (dep / "candidates").mkdir()
    shutil.copy(CAND_JSON, dep / "candidates" / f"{NEW_NAME}_candidates.json")

# 4) 올릴 파일 목록 출력
print(f"\n배포 폴더 생성: {dep}")
print("=== 올릴 파일 목록 (git add 대상) ===")
files = sorted(p for p in dep.rglob("*") if p.is_file())
for p in files:
    print("  ", p.relative_to(dep))
print(f"\n총 {len(files)}개 파일")
print("\n※ 원본 CSV·tmp·모델 캐시는 포함 안 됨 (규칙 준수).")
print("※ 기존 week17은 건드리지 않음.")

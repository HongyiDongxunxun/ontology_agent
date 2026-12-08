"""比对日志 FAIL 编号 vs output 实际缺失编号，定位根因。"""
import re
from pathlib import Path

OUTPUT_DIR = Path(r"d:\codes\ontology_agent\output")
MAX = 10533

# 1. 从所有 run_*.log 提取 FAIL 过的编号
# 日志是 UTF-16 LE 编码（有 BOM FF FE），必须用 utf-16 或 utf-16-le 读
log_text = ""
for lf in sorted(OUTPUT_DIR.glob("run_*.log")):
    raw = lf.read_bytes()
    if raw[:2] == b"\xff\xfe":
        enc = "utf-16"
    else:
        enc = "utf-8"
    log_text += lf.read_text(encoding=enc, errors="ignore") + "\n"
fail_ids = set(int(m) for m in re.findall(r"reviewed_full_(\d+)\.json\s+FAIL", log_text))
print(f"日志中 FAIL 过的唯一编号: {len(fail_ids)}")

# 2. 扫描每种文件实际缺失
patterns = [
    ("entities",             re.compile(r"^reviewed_full_(\d+)_result\.jsonl$")),
    ("entities",             re.compile(r"^reviewed_full_(\d+)_summary\.json$")),
    ("evaluative_relation",  re.compile(r"^relation_full_(\d+)\.jsonl$")),
    ("relation_verification", re.compile(r"^reviewed_full_(\d+)_verification\.jsonl$")),
]

# 日志里出现的 FAIL 错误类型
err_reasons = {}
for m in re.finditer(r"reviewed_full_(\d+)\.json\s+FAIL\s*([^\[]*?)(?=\s*\[Progress|\s*$)", log_text):
    n = int(m.group(1))
    r = m.group(2).strip() or "(empty)"
    err_reasons.setdefault(n, set()).add(r)

all_missing = None
for sub, pat in patterns:
    d = OUTPUT_DIR / sub
    if not d.exists():
        continue
    found = set()
    for f in d.iterdir():
        mm = pat.match(f.name)
        if mm:
            n = int(mm.group(1))
            if 1 <= n <= MAX:
                found.add(n)
    miss = set(range(1, MAX + 1)) - found
    all_missing = miss if all_missing is None else (all_missing & miss)

    label = f"{sub}/" + pat.pattern.strip("^$")
    in_fail = miss & fail_ids
    not_in_fail = miss - fail_ids
    print(f"\n--- {label} ---")
    print(f"  缺失总数: {len(miss)}")
    print(f"  日志记为 FAIL : {len(in_fail)}  ✅ 网络/API 连接失败导致")
    print(f"  日志没 FAIL  : {len(not_in_fail)}  ⚠️  其他原因")
    if not_in_fail:
        print(f"  非 FAIL 缺失号: {sorted(not_in_fail)}")

print(f"\n{'='*60}")
print(f"4 种类型**全部**缺失的编号: {len(all_missing)} 个")
print(f"  {sorted(all_missing)}")
print()

# 3. 全部缺失号对应的 FAIL 错误类型
if all_missing:
    print("这些编号在日志中的 FAIL 原因:")
    reasons_seen = {}
    for n in sorted(all_missing):
        rs = err_reasons.get(n, {"(日志里无 FAIL 记录)"})
        for r in rs:
            reasons_seen[r] = reasons_seen.get(r, 0) + 1
    for r, c in sorted(reasons_seen.items(), key=lambda x: -x[1]):
        print(f"  [{c:>3}] {r}")

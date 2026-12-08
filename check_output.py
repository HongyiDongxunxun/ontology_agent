"""
输出文件完整性检验程序
检查 d:/codes/ontology_agent/output 下每种带编号的文件类型
是否都有 1..MAX_EXPECTED 的连续编号，并列出缺失的编号。
"""

import os
import re
import sys
from pathlib import Path
from collections import defaultdict

OUTPUT_DIR = Path(r"d:\codes\ontology_agent\output")
MAX_EXPECTED = 10533

# 每种文件模式：(子目录, 正则)
# 正则要求有一个捕获组提取数字编号
PATTERNS = [
    ("entities",             re.compile(r"^reviewed_full_(\d+)_result\.jsonl$")),
    ("entities",             re.compile(r"^reviewed_full_(\d+)_summary\.json$")),
    ("evaluative_relation",  re.compile(r"^relation_full_(\d+)\.jsonl$")),
    ("relation_verification", re.compile(r"^reviewed_full_(\d+)_verification\.jsonl$")),
]

# 为每个模式生成显示名
def pattern_name(subdir: str, pat: re.Pattern) -> str:
    # 把正则里的 (\d+) 换成 <NUM>，首尾的 ^ $ 去掉
    s = pat.pattern.strip("^$")
    s = s.replace(r"(\d+)", "<NUM>")
    return f"{subdir}/{s}"


def scan():
    """扫描 output 目录，按模式收集每个编号集合。"""
    # key = pattern_name, value = set of int ids
    found = defaultdict(set)

    # 把子目录名 -> 绝对路径
    subdirs = {}
    for entry in OUTPUT_DIR.iterdir():
        if entry.is_dir():
            subdirs[entry.name] = entry

    for subdir_name, pat in PATTERNS:
        key = pattern_name(subdir_name, pat)
        subdir = subdirs.get(subdir_name)
        if subdir is None or not subdir.exists():
            print(f"[警告] 子目录不存在: {subdir_name}")
            continue
        for f in subdir.iterdir():
            if not f.is_file():
                continue
            m = pat.match(f.name)
            if m:
                found[key].add(int(m.group(1)))

    return found


def report(found: dict[str, set[int]]):
    """输出检验报告。"""
    expected = set(range(1, MAX_EXPECTED + 1))
    all_ok = True

    print("=" * 72)
    print(f"  输出完整性检验报告  (目标编号范围: 1 ~ {MAX_EXPECTED})")
    print("=" * 72)

    # 按固定顺序显示（与 PATTERNS 一致）
    for subdir_name, pat in PATTERNS:
        key = pattern_name(subdir_name, pat)
        nums = found.get(key, set())

        # 只关心 1..MAX_EXPECTED 范围内的缺失
        missing = sorted(expected - nums)
        extra = sorted(n for n in nums if n > MAX_EXPECTED)

        # 仅在范围内的已存在编号
        in_range = sorted(n for n in nums if 1 <= n <= MAX_EXPECTED)
        min_id = in_range[0] if in_range else "—"
        max_id = in_range[-1] if in_range else "—"

        status = "✅ 完整" if not missing else f"❌ 缺 {len(missing)} 个"
        if missing:
            all_ok = False

        print(f"\n--- {key} ---")
        print(f"  范围内已存在: {len(in_range):>6} / {MAX_EXPECTED}    编号区间: {min_id} ~ {max_id}")
        print(f"  超出范围编号: {len(extra):>6}    {status}")

        if missing:
            # 把连续的缺失段合并成区间显示
            segments = collapse_to_ranges(missing)
            preview_limit = 20
            seg_str = ", ".join(segments[:preview_limit])
            if len(segments) > preview_limit:
                seg_str += f", ... (共 {len(segments)} 段)"
            print(f"  缺失编号段:   {seg_str}")
            # 同时列出完整列表，方便脚本解析
            if len(missing) <= 200:
                print(f"  完整缺失列表: {missing}")
            else:
                print(f"  (缺失编号较多，仅输出前 200 个)")
                print(f"  {missing[:200]}")

        if extra:
            print(f"  超出范围编号(>{MAX_EXPECTED}): 前10个 = {extra[:10]}{' ...' if len(extra)>10 else ''}")

    print("\n" + "=" * 72)
    if all_ok:
        print("  🎉 所有文件类型编号 1~" + str(MAX_EXPECTED) + " 完整无缺！")
    else:
        print("  ⚠️  存在缺失，请检查上方详情。")
    print("=" * 72)

    return 0 if all_ok else 1


def collapse_to_ranges(nums: list[int]) -> list[str]:
    """把排序后的离散数字合并为连续区间字符串。"""
    if not nums:
        return []
    out = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = n
    out.append(f"{start}" if start == prev else f"{start}-{prev}")
    return out


def main():
    if not OUTPUT_DIR.exists():
        print(f"[错误] output 目录不存在: {OUTPUT_DIR}")
        return 2
    found = scan()
    return report(found)


if __name__ == "__main__":
    sys.exit(main())

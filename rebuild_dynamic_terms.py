"""
从 output/entities 中批量扫描所有满足条件的实体，收录进 dynamic_terms.json。

收录条件（与 DualAgentPipeline 第 237 行一致）：
    valid_entity == True  且  likert_confidence == 5

用法:
    python rebuild_dynamic_terms.py                # 覆盖写 dynamic_terms.json
    python rebuild_dynamic_terms.py --merge        # 合并模式：已存在的 terms 保留，再追加新的
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# 复用项目里的 DynamicTermDB（线程安全 + 去重 + trigram 索引）
sys.path.insert(0, str(Path(__file__).parent))
from pipeline.dynamic_term_db import DynamicTermDB

ENTITIES_DIR = Path(r"d:\codes\ontology_agent\output\entities")
OUTPUT_FILE = Path(r"d:\codes\ontology_agent\output\dynamic_terms.json")


def build(merge: bool = False) -> DynamicTermDB:
    db = DynamicTermDB()

    # 合并模式：先加载已有底库
    if merge and OUTPUT_FILE.exists():
        db = DynamicTermDB.from_json(str(OUTPUT_FILE))
        print(f"[合并模式] 预加载已有 {db.size():,} 个术语")

    # 扫描所有 result.jsonl
    result_files = sorted(ENTITIES_DIR.glob("*_result.jsonl"))
    if not result_files:
        print(f"[错误] 没找到 *_result.jsonl 于 {ENTITIES_DIR}")
        sys.exit(1)

    total_entities = 0
    qualified = 0
    qualified_before = db.size()  # 合并模式下已有数量

    for i, f in enumerate(result_files, 1):
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    total_entities += 1
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # 关键条件（同 dual_agent_pipeline.py:237）
                    if obj.get("valid_entity") is not True:
                        continue
                    if obj.get("likert_confidence") != 5:
                        continue

                    term = obj.get("entity") or obj.get("normalized_name") or ""
                    l3 = obj.get("l3_type_code", "")
                    if not term or not l3:
                        continue

                    qualified += 1
                    db.add(term, l3)
        except Exception as e:
            print(f"  [警告] 读取失败 {f.name}: {e}")
            continue

        if i % 1000 == 0 or i == len(result_files):
            print(f"  进度 {i:,}/{len(result_files):,}  累计实体 {total_entities:,}  合格 {qualified:,}  术语库 {db.size():,}")

    stats = db.get_stats()
    print(f"\n{'='*60}")
    print(f"  扫描结果")
    print(f"{'='*60}")
    print(f"  扫描文件数        : {len(result_files):,}")
    print(f"  实体行总数        : {total_entities:,}")
    print(f"  合格实体 (valid & likert=5): {qualified:,}  ({qualified_before:,} 已存在)")
    print(f"  最终术语库规模    : {stats['total_terms']:,}")
    print(f"  本次新增          : {stats['added'] - qualified_before:,}")
    print(f"  去重跳过          : {stats['skipped_duplicates']:,}")

    return db


def main():
    merge = "--merge" in sys.argv
    db = build(merge=merge)
    db.export(str(OUTPUT_FILE))
    print(f"\n  已导出: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

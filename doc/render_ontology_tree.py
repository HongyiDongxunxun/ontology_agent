"""
render_ontology_tree.py — 把 ontology_tree.json 渲染成横版 PNG 树状图
布局: 左根右叶, 每个 L1 一个色系, 圆角矩形节点 + 贝塞尔曲线连接
L1 / L2 显示 name_en, L3 叶子节点没有 name_en 字段, 用 code 兜底 (同为英文标识)
用法:
    python doc/render_ontology_tree.py            # 生成 doc/ontology_tree.png
    python doc/render_ontology_tree.py --png out.png
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DOC_DIR = Path(__file__).resolve().parent
JSON_PATH = DOC_DIR / "ontology_tree.json"
DEFAULT_PNG = DOC_DIR / "ontology_tree.png"

MONO_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\consola.ttf"),
    Path(r"C:\Windows\Fonts\consolab.ttf"),  # Consolas Bold
    Path(r"C:\Windows\Fonts\cour.ttf"),
]
CJK_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),  # 雅黑 Bold
    Path(r"C:\Windows\Fonts\simhei.ttf"),
]

# 每个 L1 的色系: (主色, 浅填充, 更浅填充)
PALETTES = {
    "Agent":    ("#1565c0", "#e3f2fd", "#f5f9ff"),
    "Artifact": ("#2e7d32", "#e8f5e9", "#f5fbf5"),
    "Abstract": ("#6a1b9a", "#f3e5f5", "#fbf5fd"),
    "Event":    ("#e65100", "#fff3e0", "#fffaf3"),
}
DEFAULT_PALETTE = ("#37474f", "#eceff1", "#f7f9fa")


# ===========================================================================
# 1. 节点数据结构
# ===========================================================================

@dataclass
class Node:
    name: str
    level: int              # 1=L1, 2=L2, 3=L3
    l1_key: str = ""        # 所属 L1 的 key, 用于配色
    children: list["Node"] = field(default_factory=list)
    # 布局时填充
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0


def build_tree(data: dict) -> list[Node]:
    """从 JSON 构建 Node 树, fallback_other 作为虚拟叶子拼接到 children 末尾"""
    def _convert(raw: dict, l1_key: str) -> Node:
        name = raw.get("name_en") or raw.get("code", "")
        level = raw.get("level", 0)
        node = Node(name=name, level=level, l1_key=l1_key)
        children = list(raw.get("children", []) or [])
        fallback = raw.get("fallback_other")
        if fallback:
            children.append({"code": fallback["code"], "level": level + 1})
        for child_raw in children:
            child_raw.setdefault("level", level + 1)
            node.children.append(_convert(child_raw, l1_key))
        return node

    roots: list[Node] = []
    for raw in data.get("tree", []):
        l1_key = raw.get("code", "")
        roots.append(_convert(raw, l1_key))
    return roots


# ===========================================================================
# 2. 字体
# ===========================================================================

def _try_load(candidates: list[Path], size: int) -> ImageFont.FreeTypeFont | None:
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return None


def load_mono_font(size: int) -> ImageFont.FreeTypeFont:
    return _try_load(MONO_FONT_CANDIDATES, size) or ImageFont.load_default()


def load_cjk_font(size: int) -> ImageFont.FreeTypeFont:
    return (
        _try_load(CJK_FONT_CANDIDATES, size)
        or _try_load(MONO_FONT_CANDIDATES, size)
        or ImageFont.load_default()
    )


# ===========================================================================
# 3. 布局 (后序遍历分配 y; x 由 level 决定)
# ===========================================================================

LEVEL_SIZE = {  # (width, height, font_size)
    1: (200, 56, 26),
    2: (240, 44, 20),
    3: (260, 34, 16),
}
LEVEL_X_GAP = 90     # 列间距
LEAF_V_GAP = 10      # 叶子节点垂直间距
SUBTREE_V_GAP = 30   # 不同 L1 子树之间的额外间距


def layout(roots: list[Node], padding: int) -> tuple[float, float]:
    """返回 (total_width, total_height)
    x 由 level 决定 (列对齐), y 用后序遍历分配: 叶子按顺序占位, 父节点取子节点中点
    """
    col_x = [padding]
    for lvl in (1, 2, 3):
        w = LEVEL_SIZE[lvl][0]
        col_x.append(col_x[-1] + w + LEVEL_X_GAP)
    total_width = col_x[-1] - LEVEL_X_GAP + LEVEL_SIZE[3][0] + padding

    cursor = [padding + 90]  # 顶部留白给标题

    def _walk(node: Node) -> None:
        node.width, node.height, _ = LEVEL_SIZE[node.level]
        node.x = col_x[node.level - 1]
        if not node.children:
            node.y = cursor[0] + node.height / 2
            cursor[0] += node.height + LEAF_V_GAP
            return
        for child in node.children:
            _walk(child)
        node.y = (node.children[0].y + node.children[-1].y) / 2

    for i, root in enumerate(roots):
        if i > 0:
            cursor[0] += SUBTREE_V_GAP
        _walk(root)

    total_height = cursor[0] + padding
    return total_width, total_height


# ===========================================================================
# 4. 绘制
# ===========================================================================

def draw_bezier(
    draw: ImageDraw.ImageDraw,
    x0: float, y0: float, x1: float, y1: float,
    color: str, width: int = 2,
) -> None:
    """三次贝塞尔曲线: 水平方向平滑连接父子节点"""
    cx0 = x0 + (x1 - x0) * 0.5
    cx1 = x0 + (x1 - x0) * 0.5
    steps = 24
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1 - t
        x = mt**3 * x0 + 3 * mt**2 * t * cx0 + 3 * mt * t**2 * cx1 + t**3 * x1
        y = mt**3 * y0 + 3 * mt**2 * t * y0 + 3 * mt * t**2 * y1 + t**3 * y1
        pts.append((x, y))
    draw.line(pts, fill=color, width=width)


def draw_node(
    draw: ImageDraw.ImageDraw,
    node: Node,
    font: ImageFont.FreeTypeFont,
) -> None:
    palette = PALETTES.get(node.l1_key, DEFAULT_PALETTE)
    main_color, light_fill, lighter_fill = palette

    x0 = node.x
    y0 = node.y - node.height / 2
    x1 = node.x + node.width
    y1 = node.y + node.height / 2
    radius = min(10, node.height / 4)

    if node.level == 1:
        # L1: 实心填充 + 白字
        draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=main_color)
        text_color = "#ffffff"
    elif node.level == 2:
        # L2: 浅填充 + 主色边框 + 主色文字
        draw.rounded_rectangle(
            [x0, y0, x1, y1], radius=radius,
            fill=light_fill, outline=main_color, width=2,
        )
        text_color = main_color
    else:
        # L3: 更浅填充 + 浅灰边框 + 深灰文字
        draw.rounded_rectangle(
            [x0, y0, x1, y1], radius=radius,
            fill=lighter_fill, outline="#cfd8dc", width=1,
        )
        text_color = "#37474f"

    # 文字居中
    bbox = draw.textbbox((0, 0), node.name, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x0 + (node.width - tw) / 2 - bbox[0]
    ty = y0 + (node.height - th) / 2 - bbox[1]
    draw.text((tx, ty), node.name, fill=text_color, font=font)


def render_png(
    title: str,
    subtitle: str,
    roots: list[Node],
    out_path: Path,
    padding: int = 50,
) -> None:
    # 1. 布局
    total_w, total_h = layout(roots, padding)

    # 2. 画布
    img = Image.new("RGB", (int(total_w), int(total_h)), color="white")
    draw = ImageDraw.Draw(img)

    # 3. 标题
    title_font = load_cjk_font(36)
    subtitle_font = load_mono_font(20)
    draw.text((padding, padding - 10), title, fill="#1a1a1a", font=title_font)
    draw.text((padding, padding + 40), subtitle, fill="#666666", font=subtitle_font)

    # 4. 先画连线 (保证节点覆盖在连线端点之上)
    fonts = {
        lvl: load_mono_font(LEVEL_SIZE[lvl][2]) for lvl in (1, 2, 3)
    }

    def _draw_edges(node: Node) -> None:
        palette = PALETTES.get(node.l1_key, DEFAULT_PALETTE)
        edge_color = palette[0]
        for child in node.children:
            x0 = node.x + node.width
            y0 = node.y
            x1 = child.x
            y1 = child.y
            draw_bezier(draw, x0, y0, x1, y1, edge_color, width=2)
            _draw_edges(child)

    for root in roots:
        _draw_edges(root)

    # 5. 再画节点
    def _draw_nodes(node: Node) -> None:
        draw_node(draw, node, fonts[node.level])
        for child in node.children:
            _draw_nodes(child)

    for root in roots:
        _draw_nodes(root)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


# ===========================================================================
# 5. 入口
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Render ontology tree as horizontal PNG")
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG,
                        help=f"PNG 输出路径 (默认: {DEFAULT_PNG})")
    args = parser.parse_args()

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    meta = data.get("meta", {})
    title = f"{meta.get('name', 'Ontology')} ({meta.get('version', '')})"
    counts = meta.get("counts", {})
    subtitle = (
        f"L1={counts.get('L1', '?')}   "
        f"L2={counts.get('L2', '?')}   "
        f"L3={counts.get('L3', '?')}"
    )

    roots = build_tree(data)
    render_png(title, subtitle, roots, args.png)
    print(f"[OK] PNG saved -> {args.png.resolve()}")


if __name__ == "__main__":
    main()

"""pdfrag: PDF를 GPT로 청킹하고, 임베딩 검색 결과를 근거로 GPT가 답하는 도구.

사용법
    python pdfrag.py build pdfs/            PDF 폴더(또는 파일)로 인덱스 생성
    python pdfrag.py ask "질문"             질문 1건
    python pdfrag.py chat                   터미널 대화
    python pdfrag.py search "질문"          검색 결과만 확인 (GPT 답변 없음)

구축 단계
    1) 레이아웃 추출 (로컬): 본문 줄, 표(HTML용 격자), 수식 영역(PNG), 그림(PNG) 분리,
       반복되는 머리글·바닥글 제거
    2) 수식 이미지를 GPT로 LaTeX 변환, 그림 이미지를 GPT로 설명문 작성
    3) 줄 번호를 붙여 GPT에 보내고 청크 시작 줄만 JSON으로 받음
    4) 후처리 (로컬): 쪽 경계에서 나뉜 조항 합치기, 제목만 있는 청크 제거,
       섹션 경로와 조항 표기(ref) 부여, 표를 HTML로, 수식을 LaTeX로 치환,
       그림을 인용한 조항에 그림 연결
    5) 청크를 임베딩해서 index/ 폴더에 저장

문답 단계
    1) 질문을 임베딩
    2) 저장된 벡터와 비교해 상위 k개 청크 선택 (로컬)
    3) 청크와 질문을 GPT에 보내 답변 생성
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from openai import OpenAI

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


# ---------------------------------------------------------------------------
# .env 읽기 (pdfrag.py 와 같은 폴더)
# ---------------------------------------------------------------------------

ENV_PATH = Path(__file__).resolve().parent / ".env"


def _load_env_file() -> None:
    """.env 를 읽어 환경 변수로 등록. 이미 값이 있으면 유지."""
    if not ENV_PATH.is_file():
        return
    for line in ENV_PATH.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and not os.environ.get(key):
            os.environ[key] = value


_load_env_file()


# ---------------------------------------------------------------------------
# 설정 (환경 변수 또는 .env 로 변경)
# ---------------------------------------------------------------------------

CHUNK_MODEL = os.environ.get("PDFRAG_CHUNK_MODEL", "gpt-6.2-sol")
ANSWER_MODEL = os.environ.get("PDFRAG_ANSWER_MODEL", "gpt-6.2-sol")
VISION_MODEL = os.environ.get("PDFRAG_VISION_MODEL", CHUNK_MODEL)
EMBED_MODEL = os.environ.get("PDFRAG_EMBED_MODEL", "text-embedding-3-small")

# 비워 두면 모델 기본값. none / low / medium / high 등
CHUNK_REASONING = os.environ.get("PDFRAG_CHUNK_REASONING", "low")
VISION_REASONING = os.environ.get("PDFRAG_VISION_REASONING", "low")
ANSWER_REASONING = os.environ.get("PDFRAG_ANSWER_REASONING", "")

WINDOW_PAGES = int(os.environ.get("PDFRAG_WINDOW_PAGES", "3"))
MAX_CARRY_LINES = 250
MAX_CHUNK_TOKENS = 1000
EMBED_BATCH = 64
TOP_K = 8
HISTORY_TURNS = 4
JSON_RETRIES = 3

# 레이아웃 추출 방식이 바뀌면 올린다 (캐시 무효화)
LAYOUT_VERSION = 5

# 머리글·바닥글 영역 (쪽 높이 대비)
MARGIN_TOP = 0.08
MARGIN_BOTTOM = 0.92
REPEAT_PAGES = 3

MAX_DRAWINGS = 20000

# 수식 검출 (본문)
EQ_MAX_HEIGHT = 110.0
EQ_MIN_WIDTH = 25.0
EQ_MIN_HEIGHT = 6.0
EQ_GAP_X = 14.0
EQ_GAP_Y = 8.0
EQ_MIN_FILL_ITEMS = 15
EQ_MIN_FILL_RATIO = 0.6
# 수식 검출 (표 안: 칸이 좁으므로 기준을 낮추고 묶는 거리를 줄임)
EQ_TABLE_MAX_HEIGHT = 60.0
EQ_TABLE_MIN_WIDTH = 8.0
EQ_TABLE_MIN_HEIGHT = 5.0
EQ_TABLE_GAP_X = 6.0
EQ_TABLE_GAP_Y = 6.0
EQ_TABLE_MIN_FILL_ITEMS = 6
EQ_MAX_LATEX_CHARS = 800
VISION_WORKERS = 4

# 그림 검출
FIG_GAP = 20.0
FIG_MIN_HEIGHT = 30.0
FIG_MIN_WIDTH = 50.0
FIG_CAPTION_DISTANCE = 80.0
FIG_STACK_DISTANCE = 30.0
FIG_MAX_DESC_CHARS = 1500

TABLE_RE = re.compile(r"\[\[TABLE:(\d+)\]\]")
EQ_RE = re.compile(r"\[\[EQ:(\d+)\]\]")
FIG_RE = re.compile(r"\s*\[\[FIG:(\d+)\]\]")
FIG_CAP_RE = re.compile(r"^(Figure|Fig\.)\s*([A-Z]?\d+)(\s+\S|$)")
FIG_REF_RE = re.compile(r"\b(?:Figure|Fig\.)\s*([A-Z]?\d+)")
TOP_RE = re.compile(r"^(SECTION|CHAPTER|APPENDIX|PART)\s+(\d+[A-Z]?|[A-Z])\b")
TOP_ABBR = {"SECTION": "Sec.", "CHAPTER": "Ch.", "APPENDIX": "App.", "PART": "Pt."}
NUM_ID_RE = re.compile(r"^([A-Z]\.)?\d+(\.\d+)*$")
PREFIX_RE = re.compile(r"Pt\.\s*(\d+)\s*Ch\.\s*(\d+)")
TAG_RE = re.compile(r"</?(table|tr|td|th)\b[^>]*>")


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------

class Usage:
    """API 토큰 사용량 누적."""

    def __init__(self) -> None:
        self.chat_in = 0
        self.chat_out = 0
        self.embed_in = 0

    def add_chat(self, usage) -> None:
        if usage is None:
            return
        self.chat_in += getattr(usage, "prompt_tokens", 0) or 0
        self.chat_out += getattr(usage, "completion_tokens", 0) or 0

    def add_embed(self, usage) -> None:
        if usage is None:
            return
        self.embed_in += getattr(usage, "total_tokens", 0) or 0

    def report(self) -> str:
        return (
            f"토큰 사용량: GPT 입력 {self.chat_in:,} / GPT 출력 {self.chat_out:,} "
            f"/ 임베딩 {self.embed_in:,}"
        )


_encoder = None


def count_tokens(text: str) -> int:
    """토큰 수 추정. tiktoken을 쓸 수 없으면 글자 수로 근사."""
    global _encoder
    if _encoder is None:
        try:
            import tiktoken

            _encoder = tiktoken.get_encoding("o200k_base")
        except Exception:
            _encoder = False
    if _encoder is False:
        return max(1, len(text) // 2)
    return len(_encoder.encode(text))


def make_client() -> OpenAI:
    if not os.environ.get("OPENAI_API_KEY"):
        state = "있음" if ENV_PATH.is_file() else "없음"
        sys.exit(
            "OPENAI_API_KEY를 찾지 못했습니다.\n"
            f"  .env 위치: {ENV_PATH} ({state})\n"
            "  .env 안에 OPENAI_API_KEY=sk-... 형식의 줄이 있는지 확인하세요."
        )
    return OpenAI(max_retries=5, timeout=300)


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _inside(rect, x: float, y: float) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def _center(rect) -> tuple[float, float]:
    return (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2


def starts_with_id(text: str, sid: str) -> bool:
    return text == sid or text.startswith(sid + " ")


# ---------------------------------------------------------------------------
# 1) 레이아웃 추출: 표
# ---------------------------------------------------------------------------

def find_table_candidates(page) -> list:
    """표 후보 목록 [(bbox, table)]. 2행 2열 미만은 제외."""
    try:
        tabs = list(page.find_tables().tables)
    except Exception:
        return []
    out = []
    for tab in tabs:
        try:
            if tab.row_count < 2 or tab.col_count < 2:
                continue
            out.append((tuple(float(v) for v in tab.bbox), tab))
        except Exception:
            continue
    return out


def cell_text(page, rect) -> str:
    txt = page.get_text("text", clip=pymupdf.Rect(rect))
    return " ".join(txt.split())


def table_grid(page, tab, bbox, cell_eqs: list):
    """표를 격자로 변환. 반환: (격자, 열 경계 x 목록, 행 위쪽 y 목록) 또는 None.

    칸은 {"t": 텍스트, "rs": rowspan, "cs": colspan}, 병합에 가려진 칸은 None.
    구조를 해석할 수 없으면 None 을 반환한다 (그 표는 일반 본문 줄로 남는다).
    """
    rows = list(tab.rows)
    ncols = tab.col_count
    nrows = len(rows)
    col_x: list = [None] * ncols
    row_y: list = [None] * nrows
    for r, row in enumerate(rows):
        cells = list(row.cells)
        if len(cells) != ncols:
            return None
        for c, cell in enumerate(cells):
            if cell is None:
                continue
            if col_x[c] is None or cell[0] < col_x[c]:
                col_x[c] = cell[0]
            if row_y[r] is None or cell[1] < row_y[r]:
                row_y[r] = cell[1]
    if any(v is None for v in col_x) or any(v is None for v in row_y):
        return None
    col_edges = [float(v) for v in col_x] + [float(bbox[2])]
    row_edges = [float(v) for v in row_y] + [float(bbox[3])]

    grid: list = [[None] * ncols for _ in range(nrows)]
    filled = 0
    for r, row in enumerate(rows):
        for c, cell in enumerate(row.cells):
            if cell is None:
                continue
            x0, y0, x1, y1 = cell
            cs = 1
            for c2 in range(c + 1, ncols):
                if (col_edges[c2] + col_edges[c2 + 1]) / 2 < x1:
                    cs += 1
                else:
                    break
            rs = 1
            for r2 in range(r + 1, nrows):
                if (row_edges[r2] + row_edges[r2 + 1]) / 2 < y1:
                    rs += 1
                else:
                    break
            text = cell_text(page, cell)
            for rect, key in cell_eqs:
                cx, cy = _center(rect)
                if _inside(cell, cx, cy):
                    text = f"{text} [[EQ:{key}]]".strip()
            if text:
                filled += 1
            grid[r][c] = {"t": text, "rs": rs, "cs": cs}
    if filled < 2:
        return None
    return grid, col_edges, row_edges[:-1]


def horizontal_rules(rects: list[dict], bbox) -> list[float]:
    """표 안에 그려진 가로선의 y 좌표 목록 (행 경계). 칸 사각형의 위·아래 변도 포함한다."""
    width = bbox[2] - bbox[0]
    ys: list[float] = []

    def add_rect(x0, y0, x1, y1):
        w = abs(x1 - x0)
        h = abs(y1 - y0)
        if h < 2 and w >= 0.3 * width:
            ys.append((y0 + y1) / 2)
        elif h >= 5 and w >= 20:
            ys.extend([min(y0, y1), max(y0, y1)])

    for r in rects:
        x0, y0, x1, y1 = r["rect"]
        if x1 < bbox[0] - 2 or x0 > bbox[2] + 2 or y1 < bbox[1] - 2 or y0 > bbox[3] + 2:
            continue
        for item in r.get("items", []):
            try:
                kind = item[0]
                if kind == "l":
                    p1, p2 = item[1], item[2]
                    if abs(p1.y - p2.y) < 1 and abs(p1.x - p2.x) >= 0.3 * width:
                        ys.append((p1.y + p2.y) / 2)
                elif kind == "re":
                    q = item[1]
                    add_rect(q.x0, q.y0, q.x1, q.y1)
                elif kind == "qu":
                    q = item[1].rect
                    add_rect(q.x0, q.y0, q.x1, q.y1)
            except Exception:
                continue

    inner = sorted(float(y) for y in ys if bbox[1] + 2 < y < bbox[3] - 2)
    out: list[float] = []
    for y in inner:
        if not out or y - out[-1] > 3:
            out.append(y)
    return out


def _rule_groups(n: int, row_tops: list, bottom: float, rules: list[float]) -> list:
    """가로선 사이에 있는 행끼리 묶는다."""
    def band(r: int) -> int:
        y1 = row_tops[r + 1] if r + 1 < n else bottom
        cy = (row_tops[r] + y1) / 2
        return sum(1 for y in rules if y < cy)

    groups: list[list[int]] = []
    last = None
    for r in range(n):
        b = band(r)
        if groups and b == last:
            groups[-1].append(r)
        else:
            groups.append([r])
        last = b
    return groups


def _alignment_groups(grid: list):
    """가로선이 없는 표에서, 첫 열 글자만 있는 줄(L)과 값이 있는 줄(V)의 배치로 행을 묶는다.

    - 본문 첫 줄이 L 이면 값이 세로 가운데에 놓인 표로 본다:
      V 앞에 L 이 k 줄 있으면 뒤의 L k 줄까지 같은 행이다.
    - 본문 첫 줄이 V 이면 값이 위쪽에 놓인 표로 본다: L 줄은 바로 앞 V 줄의 행에 속한다.
    머리글(0행)은 그대로 둔다. 적용할 수 없으면 None.
    """
    n = len(grid)
    kinds = [""]
    for r in range(1, n):
        row = grid[r]
        if any(c is None or c["rs"] != 1 or c["cs"] != 1 for c in row):
            return None
        kinds.append("V" if any(c["t"] for c in row[1:]) else "L")
    if "L" not in kinds:
        return None

    groups: list[list[int]] = [[0]]
    if kinds[1] == "V":
        for r in range(1, n):
            if kinds[r] == "V":
                groups.append([r])
            else:
                groups[-1].append(r)
        return groups

    i = 1
    while i < n:
        start = i
        while i < n and kinds[i] == "L":
            i += 1
        before = i - start
        if i == n:
            if len(groups) > 1:
                groups[-1].extend(range(start, n))
            else:
                groups.append(list(range(start, n)))
            break
        group = list(range(start, i + 1))
        i += 1
        taken = 0
        while i < n and kinds[i] == "L" and taken < before:
            group.append(i)
            i += 1
            taken += 1
        groups.append(group)
    return groups


def merge_split_rows(grid: list, row_tops: list, bottom: float, rules: list[float]) -> list:
    """한 행의 여러 줄이 각각 행으로 잡힌 표를 고친다.

    표에 가로선이 그려져 있으면 같은 두 가로선 사이의 행들을 한 행으로 합친다.
    가로선이 없으면 첫 열 글자만 있는 줄과 값이 있는 줄의 배치로 묶는다.
    첫 열에만 글자가 있는 행이 드물거나(줄이 쪼개진 표가 아님), 합칠 행에 병합 칸이 있으면
    그대로 둔다.
    """
    n = len(grid)
    if n < 3:
        return grid

    def simple(r: int) -> bool:
        return all(c is not None and c["rs"] == 1 and c["cs"] == 1 for c in grid[r])

    label_only = [
        r for r in range(1, n)
        if simple(r) and grid[r][0]["t"] and not any(c["t"] for c in grid[r][1:])
    ]
    if len(label_only) < 0.3 * (n - 1):
        return grid

    groups = _rule_groups(n, row_tops, bottom, rules) if rules else _alignment_groups(grid)
    if not groups or len(groups) == n or len(groups) < 2:
        return grid
    for group in groups:
        if len(group) > 1 and not all(simple(r) for r in group):
            return grid

    out = []
    ncols = len(grid[0])
    for group in groups:
        if len(group) == 1:
            out.append(grid[group[0]])
            continue
        row = []
        for c in range(ncols):
            texts = [grid[r][c]["t"] for r in group if grid[r][c]["t"]]
            row.append({"t": " ".join(texts), "rs": 1, "cs": 1})
        out.append(row)
    return out


def render_table(grid: list, eq_fn) -> str:
    parts = ["<table>"]
    for row in grid:
        parts.append("<tr>")
        for cell in row:
            if cell is None:
                continue
            attrs = ""
            if cell["rs"] > 1:
                attrs += f' rowspan="{cell["rs"]}"'
            if cell["cs"] > 1:
                attrs += f' colspan="{cell["cs"]}"'
            parts.append(f"<td{attrs}>{html.escape(eq_fn(cell['t']), quote=False)}</td>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


def header_rows(grid: list) -> int:
    """머리글 행 수. 첫 행의 rowspan 최댓값."""
    if len(grid) < 2:
        return 1
    n = 1
    for cell in grid[0]:
        if cell is not None:
            n = max(n, cell["rs"])
    return max(1, min(n, len(grid) - 1))


def fill_down(grid: list) -> list:
    """rowspan 을 풀어 각 행이 독립적으로 읽히게 한다 (표를 나눠 저장할 때 사용)."""
    out = [[(dict(c) if c else None) for c in row] for row in grid]
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell and cell["rs"] > 1:
                for rr in range(r + 1, min(r + cell["rs"], len(grid))):
                    if out[rr][c] is None:
                        out[rr][c] = {"t": cell["t"], "rs": 1, "cs": cell["cs"]}
                out[r][c]["rs"] = 1
    return out


def _row_sig(row: list) -> list:
    return [(c["t"] if c else None) for c in row]


def _row_words(rows: list) -> list:
    return sorted(w for row in rows for c in row if c for w in c["t"].split())


def remap_columns(grid: list, x_from: list, x_to: list) -> list:
    """열 수가 다른 이어지는 표를 앞 표의 열 위치에 맞춰 다시 배치한다.

    이어지는 표의 각 열을, 그 열의 가운데 x 좌표가 속하는 앞 표의 열로 옮긴다.
    같은 열로 모인 글자는 이어 붙인다.
    """
    n_to = len(x_to) - 1

    def target(j: int) -> int:
        x = (x_from[j] + x_from[j + 1]) / 2
        for i in range(n_to):
            if x_to[i] <= x < x_to[i + 1]:
                return i
        return 0 if x < x_to[0] else n_to - 1

    out = []
    for row in grid:
        cells: list = [[] for _ in range(n_to)]
        for j, cell in enumerate(row):
            if cell and cell["t"] and j + 1 < len(x_from):
                cells[target(j)].append(cell["t"])
        if any(cells):
            out.append([{"t": " ".join(c), "rs": 1, "cs": 1} for c in cells])
    return out


def merge_tables(a: dict, b: dict):
    """쪽을 넘어간 표 합치기. 합칠 수 없으면 None."""
    ga = a["grid"]
    gb = b["grid"]
    if not ga or not gb:
        return None
    if len(ga[0]) != len(gb[0]):
        if not a.get("x") or not b.get("x"):
            return None
        gb = remap_columns(gb, b["x"], a["x"])
        if not gb:
            return {"grid": ga, "x": a.get("x")}
    h = header_rows(ga)
    if len(gb) > h and [_row_sig(r) for r in gb[:h]] == [_row_sig(r) for r in ga[:h]]:
        gb = gb[h:]
    elif len(gb) > 1 and _row_words(gb[:1]) == _row_words(ga[:h]):
        gb = gb[1:]
    return {"grid": ga + gb, "x": a.get("x")}


def table_pieces(grid: list, eq_fn) -> list[str]:
    """표를 HTML 로. 토큰 한도를 넘으면 머리글 행을 반복하며 여러 표로 나눈다."""
    full = render_table(grid, eq_fn)
    if count_tokens(full) <= MAX_CHUNK_TOKENS or len(grid) < 3:
        return [full]
    flat = fill_down(grid)
    h = header_rows(grid)
    head = flat[:h]
    body = flat[h:]
    head_tokens = count_tokens(render_table(head, eq_fn))
    parts: list[str] = []
    cur: list = []
    cur_tokens = head_tokens
    for row in body:
        t = count_tokens(render_table([row], eq_fn))
        if cur and cur_tokens + t > MAX_CHUNK_TOKENS:
            parts.append(render_table(head + cur, eq_fn))
            cur = []
            cur_tokens = head_tokens
        cur.append(row)
        cur_tokens += t
    if cur:
        parts.append(render_table(head + cur, eq_fn))
    return parts or [full]


# ---------------------------------------------------------------------------
# 1) 레이아웃 추출: 벡터 도형 (수식, 그림)
# ---------------------------------------------------------------------------

def drawing_rects(page, table_rects: list, width: float, height: float) -> list[dict]:
    """쪽의 벡터 도형을 사각형 정보 목록으로."""
    try:
        drawings = page.get_drawings()
    except Exception:
        return []
    if not drawings or len(drawings) > MAX_DRAWINGS:
        return []
    out = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        kind = d.get("type") or ""
        fill = d.get("fill")
        items = d.get("items") or []
        out.append({
            "rect": (x0, y0, x1, y1),
            "w": x1 - x0,
            "h": y1 - y0,
            "margin": cy < MARGIN_TOP * height or cy > MARGIN_BOTTOM * height,
            "table": any(_inside(tb, cx, cy) for tb in table_rects),
            "fill": "f" in kind and fill is not None and not all(v >= 0.95 for v in fill),
            "stroke": "s" in kind,
            "weight": max(1, len(items)),
            "plain": len(items) == 1 and items[0][0] in ("re", "qu"),
            "items": items,
        })
    return out


def cluster(rects: list, gap_x: float, gap_y: float) -> list:
    """가까운 사각형끼리 묶는다. 입력·출력 항목: [x0, y0, x1, y1, 개수, 채움 개수]."""
    clusters: list = []
    for x0, y0, x1, y1, n, nf in sorted(rects, key=lambda t: (t[1], t[0])):
        merged = True
        while merged:
            merged = False
            keep = []
            for c in clusters:
                if (c[0] <= x1 + gap_x and c[2] >= x0 - gap_x
                        and c[1] <= y1 + gap_y and c[3] >= y0 - gap_y):
                    x0 = min(x0, c[0])
                    y0 = min(y0, c[1])
                    x1 = max(x1, c[2])
                    y1 = max(y1, c[3])
                    n += c[4]
                    nf += c[5]
                    merged = True
                else:
                    keep.append(c)
            clusters = keep
        clusters.append([x0, y0, x1, y1, n, nf])
    return clusters


def equation_clusters(rects: list[dict], width: float) -> tuple[list, list]:
    """글자 외곽선으로 그려진 수식 영역 후보. 반환: (본문 수식, 표 안 수식), 각 항목 (x0, y0, x1, y1).

    채워진 벡터 도형이 가까이 모여 있고 높이가 낮은 묶음을 수식으로 본다.
    그림 조각이 섞일 수 있으며, 그런 것은 LaTeX 변환 단계에서 걸러진다.
    """
    free = []
    in_table = []
    for r in rects:
        if r["margin"] or not (r["fill"] or r["stroke"]):
            continue
        if r["w"] > 0.6 * width or r["h"] > EQ_MAX_HEIGHT:
            continue
        thin_limit = 15 if r["table"] else 60
        if min(r["w"], r["h"]) < 1.5 and max(r["w"], r["h"]) > thin_limit:
            continue
        if r["table"] and r["plain"]:
            continue
        item = (*r["rect"], r["weight"], r["weight"] if r["fill"] else 0)
        (in_table if r["table"] else free).append(item)

    def accept(clusters, max_h, min_h, min_w, min_fill):
        out = []
        for x0, y0, x1, y1, n, nf in clusters:
            w = x1 - x0
            h = y1 - y0
            if h > max_h or h < min_h or w < min_w:
                continue
            if nf < min_fill or nf / max(n, 1) < EQ_MIN_FILL_RATIO:
                continue
            out.append((x0, y0, x1, y1))
        out.sort(key=lambda t: (t[1], t[0]))
        return out

    return (
        accept(cluster(free, EQ_GAP_X, EQ_GAP_Y),
               EQ_MAX_HEIGHT, EQ_MIN_HEIGHT, EQ_MIN_WIDTH, EQ_MIN_FILL_ITEMS),
        accept(cluster(in_table, EQ_TABLE_GAP_X, EQ_TABLE_GAP_Y),
               EQ_TABLE_MAX_HEIGHT, EQ_TABLE_MIN_HEIGHT, EQ_TABLE_MIN_WIDTH,
               EQ_TABLE_MIN_FILL_ITEMS),
    )


def graphic_blocks(page, rects: list[dict], width: float, height: float) -> list:
    """그림 후보 영역 [(x0, y0, x1, y1)]. 표 밖의 벡터 도형과 삽입 이미지를 묶은 것."""
    boxes = []
    for r in rects:
        if r["margin"] or r["table"]:
            continue
        if (r["w"] > 0.9 * width and r["h"] < 3) or (r["h"] > 0.9 * height and r["w"] < 3):
            continue
        if r["w"] * r["h"] > 0.7 * width * height:
            continue
        boxes.append((*r["rect"], 1, 0))
    try:
        infos = page.get_image_info()
    except Exception:
        infos = []
    for info in infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        x0, y0, x1, y1 = (float(v) for v in bbox)
        cy = (y0 + y1) / 2
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        if cy < MARGIN_TOP * height or cy > MARGIN_BOTTOM * height:
            continue
        boxes.append((x0, y0, x1, y1, 1, 0))
    out = []
    for x0, y0, x1, y1, _, _ in cluster(boxes, FIG_GAP, FIG_GAP):
        if y1 - y0 >= FIG_MIN_HEIGHT and x1 - x0 >= FIG_MIN_WIDTH:
            out.append((x0, y0, x1, y1))
    return out


def save_crop(page, rect, path: Path, pad: float = 3.0, dpi: int = 200) -> bool:
    try:
        clip = pymupdf.Rect(rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad) & page.rect
        if clip.is_empty:
            return False
        pix = page.get_pixmap(clip=clip, dpi=dpi)
        pix.save(str(path))
        return path.stat().st_size > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1) 레이아웃 추출: 본문 줄
# ---------------------------------------------------------------------------

def text_lines(page) -> list:
    """본문 줄 [x0, y0, x1, y1, text, bold]. 회전된 글자와 흰색 글자는 제외."""
    out = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return out
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            direction = line.get("dir", (1.0, 0.0))
            if abs(direction[0] - 1.0) > 0.01 or abs(direction[1]) > 0.01:
                continue
            spans = [
                s for s in line.get("spans", [])
                if s.get("color") != 0xFFFFFF and s.get("text", "").strip()
            ]
            text = "".join(
                s.get("text", "") for s in line.get("spans", []) if s.get("color") != 0xFFFFFF
            ).strip()
            if not text or not spans:
                continue
            bold = all(
                (s.get("flags", 0) & 16) or "bold" in s.get("font", "").lower() for s in spans
            )
            x0, y0, x1, y1 = line["bbox"]
            out.append([x0, y0, x1, y1, " ".join(text.split()), bool(bold)])
    return out


def build_rows(items: list) -> list:
    """[x0, y0, x1, y1, text] 항목을 위에서 아래로, 같은 높이는 왼쪽부터 이어 붙여 줄로 만든다."""
    items.sort(key=lambda it: (it[1], it[0]))
    groups: list = []
    cur: list = []
    band = (0.0, 0.0)
    for it in items:
        cy = (it[1] + it[3]) / 2
        if cur and band[0] <= cy <= band[1]:
            cur.append(it)
        else:
            if cur:
                groups.append(cur)
            cur = [it]
            band = (it[1], it[3])
    if cur:
        groups.append(cur)

    rows = []
    for group in groups:
        group.sort(key=lambda it: it[0])
        y0 = min(it[1] for it in group)
        y1 = max(it[3] for it in group)
        rows.append([y0, y1, " ".join(it[4] for it in group)])
    return rows


def find_figures(page, lines: list, blocks: list, figures: dict, fig_dir: Path,
                 stem: str, pno: int) -> tuple[list, set]:
    """그림 캡션 줄과 가까운 그림 영역을 짝지어 PNG 로 저장.

    캡션 줄 텍스트 끝에 [[FIG:n]] 을 붙인다. 반환: (그림 영역 목록, 캡션 줄 번호 집합)
    """
    caps = [i for i, ln in enumerate(lines) if FIG_CAP_RE.match(ln[4])]
    if any(lines[i][5] for i in caps):
        caps = [i for i in caps if lines[i][5]]
    caps.sort(key=lambda i: lines[i][1])

    boxes: list = []
    cap_idx: set = set()
    used: set = set()
    for i in caps:
        _, y0, _, y1 = lines[i][:4]
        best = None
        above = True
        for bi, b in enumerate(blocks):
            if bi in used:
                continue
            gap = y0 - b[3]
            if -5 <= gap <= FIG_CAPTION_DISTANCE and (best is None or gap < best[0]):
                best = (gap, bi)
        if best is None:
            above = False
            for bi, b in enumerate(blocks):
                if bi in used:
                    continue
                gap = b[1] - y1
                if -5 <= gap <= FIG_CAPTION_DISTANCE and (best is None or gap < best[0]):
                    best = (gap, bi)
        if best is None:
            continue
        used.add(best[1])
        box = list(blocks[best[1]])

        # 여러 덩어리로 그려진 그림: 사이에 본문 줄이 없으면 위쪽 덩어리도 합친다
        changed = above
        while changed:
            changed = False
            for bj, b in enumerate(blocks):
                if bj in used:
                    continue
                gap = box[1] - b[3]
                if not (-5 <= gap <= FIG_STACK_DISTANCE):
                    continue
                if any(b[3] <= (ln[1] + ln[3]) / 2 <= box[1] for ln in lines):
                    continue
                box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
                used.add(bj)
                changed = True

        key = str(len(figures))
        name = f"{stem}_p{pno + 1}_fig{key}.png"
        if not save_crop(page, box, fig_dir / name, pad=6.0, dpi=150):
            continue
        figures[key] = {"page": pno + 1, "file": name, "caption": lines[i][4], "desc": None}
        lines[i][4] = f"{lines[i][4]} [[FIG:{key}]]"
        boxes.append(tuple(box))
        cap_idx.add(i)
    return boxes, cap_idx


def extract_layout(pdf_path: Path, eq_dir: Path, fig_dir: Path) -> dict:
    """PDF 에서 본문 줄, 표, 수식 영역, 그림을 추출.

    반환: {"pages": [[줄, ...], ...], "prefix": [쪽별 문서 위치],
           "tables": {...}, "equations": {...}, "figures": {...}}
    본문 줄에는 표 자리에 [[TABLE:n]], 수식 자리에 [[EQ:n]], 그림 캡션 끝에 [[FIG:n]] 이 들어간다.
    """
    stem = pdf_path.stem
    page_rows: list = []
    heights: list = []
    tables: dict = {}
    equations: dict = {}
    figures: dict = {}

    with pymupdf.open(pdf_path) as doc:
        n_pages = doc.page_count
        for pno, page in enumerate(doc):
            width = float(page.rect.width)
            height = float(page.rect.height)
            cands = find_table_candidates(page)
            cand_rects = [tb for tb, _ in cands]
            rects = drawing_rects(page, cand_rects, width, height)
            lines = text_lines(page)

            blocks = graphic_blocks(page, rects, width, height)
            fig_boxes, cap_idx = find_figures(page, lines, blocks, figures, fig_dir, stem, pno)

            def in_figure(rect) -> bool:
                cx, cy = _center(rect)
                return any(_inside(fb, cx, cy) for fb in fig_boxes)

            free, in_table = equation_clusters(rects, width)
            free = [r for r in free if not in_figure(r)]

            cell_eqs: list = [[] for _ in cands]
            for rect in in_table:
                cx, cy = _center(rect)
                ti = next((i for i, tb in enumerate(cand_rects) if _inside(tb, cx, cy)), None)
                if ti is not None:
                    cell_eqs[ti].append(rect)

            def add_equation(rect):
                key = str(len(equations))
                name = f"{stem}_p{pno + 1}_{key}.png"
                if not save_crop(page, rect, eq_dir / name):
                    return None
                equations[key] = {"page": pno + 1, "file": name, "latex": None}
                return key

            items: list = []
            table_rects: list = []
            for i, (tb, tab) in enumerate(cands):
                keyed = []
                for rect in cell_eqs[i]:
                    key = add_equation(rect)
                    if key is not None:
                        keyed.append((rect, key))
                try:
                    result = table_grid(page, tab, tb, keyed)
                except Exception:
                    result = None
                if result is None:
                    for rect, key in keyed:
                        items.append([rect[0], rect[1], rect[2], rect[3], f"[[EQ:{key}]]"])
                    continue
                grid, col_edges, row_tops = result
                grid = merge_split_rows(grid, row_tops, float(tb[3]), horizontal_rules(rects, tb))
                tkey = str(len(tables))
                tables[tkey] = {"page": pno + 1, "grid": grid, "x": col_edges}
                table_rects.append(tb)
                items.append([tb[0], tb[1], tb[2], tb[3], f"[[TABLE:{tkey}]]"])

            for rect in free:
                key = add_equation(rect)
                if key is not None:
                    items.append([rect[0], rect[1], rect[2], rect[3], f"[[EQ:{key}]]"])

            for i, ln in enumerate(lines):
                cx, cy = _center(ln)
                if i not in cap_idx:
                    if any(_inside(tb, cx, cy) for tb in table_rects):
                        continue
                    if any(_inside(fb, cx, cy) for fb in fig_boxes):
                        continue
                items.append([ln[0], ln[1], ln[2], ln[3], ln[4]])

            page_rows.append(build_rows(items))
            heights.append(height)
            if (pno + 1) % 50 == 0 or pno + 1 == n_pages:
                print(f"  {pdf_path.name}: 레이아웃 {pno + 1}/{n_pages}쪽", flush=True)

    def in_margin(y0: float, y1: float, h: float) -> bool:
        cy = (y0 + y1) / 2
        return cy < MARGIN_TOP * h or cy > MARGIN_BOTTOM * h

    def norm(text: str) -> str:
        return re.sub(r"\d+", "#", text)

    # 여러 쪽에 반복되는 머리글·바닥글 찾기 (숫자는 같은 것으로 취급)
    counts: dict = {}
    for rows, h in zip(page_rows, heights):
        seen = set()
        for y0, y1, text in rows:
            if "[[" not in text and in_margin(y0, y1, h):
                seen.add(norm(text))
        for s in seen:
            counts[s] = counts.get(s, 0) + 1

    pages: list = []
    prefix: list = []
    last_prefix = ""
    for rows, h in zip(page_rows, heights):
        keep = []
        for y0, y1, text in rows:
            repeated = (
                "[[" not in text
                and in_margin(y0, y1, h)
                and counts.get(norm(text), 0) >= REPEAT_PAGES
            )
            if repeated:
                m = PREFIX_RE.search(text)
                if m:
                    last_prefix = f"Pt.{m.group(1)} Ch.{m.group(2)}"
                continue
            keep.append(text)
        pages.append(keep)
        prefix.append(last_prefix)

    return {
        "pages": pages, "prefix": prefix,
        "tables": tables, "equations": equations, "figures": figures,
    }


def get_layout(pdf_path: Path, cache_dir: Path, eq_dir: Path, fig_dir: Path) -> tuple[dict, Path]:
    """레이아웃을 캐시에서 읽거나 새로 추출."""
    stat = pdf_path.stat()
    path = cache_dir / f"{pdf_path.stem}.layout.json"
    if path.exists():
        data = load_json(path)
        if (data.get("size") == stat.st_size and data.get("mtime") == int(stat.st_mtime)
                and data.get("version") == LAYOUT_VERSION):
            return data, path
    layout = extract_layout(pdf_path, eq_dir, fig_dir)
    layout.update({"size": stat.st_size, "mtime": int(stat.st_mtime), "version": LAYOUT_VERSION})
    save_json(path, layout)
    return layout, path


# ---------------------------------------------------------------------------
# 2) 이미지 -> 텍스트 (수식 LaTeX, 그림 설명)
# ---------------------------------------------------------------------------

EQ_SYSTEM = r"""You transcribe a cropped image from an engineering rule document into LaTeX.

- Output only the LaTeX of the mathematical expression. No $ delimiters, no code fences, no commentary.
- Transcribe exactly what is printed, including the left-hand side and any conditions. Do not complete, simplify or invent anything that is not visible, and do not drop anything that is printed, even a factor of 1.
- A multiplication cross between two quantities is \times, not the letter x.
- Read subscripts and superscripts carefully. Multi-letter subscripts stay together, for example R_{eH}, \tau_{eH}, \ell_{bdg}, h_{f-ctr}. A factor printed next to a fraction is a product, not an exponent. Keep upper and lower case as printed.
- If the image is not a mathematical expression (a drawing fragment, a dimension line, a figure label, a table border, plain words), output exactly NONE."""

FIG_SYSTEM = """You describe a figure cropped from an engineering rule document, so that the figure can be found by text search and used when answering questions.

- Write 3 to 6 plain sentences in English.
- State what the figure shows, which symbols, dimensions and labels are marked and what each one marks, and any values printed in the figure.
- Use only what is visible in the image and the caption. Do not guess values, meanings or requirements that are not shown.
- If the image contains no figure, output exactly NONE."""


def clean_latex(text: str):
    """모델 출력 정리. 수식이 아니면 "", 비정상 출력이면 None."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*", "", text)
        text = text.rstrip("`").strip()
    text = text.strip("$").strip()
    if not text or text.upper().startswith("NONE"):
        return ""
    if len(text) > EQ_MAX_LATEX_CHARS:
        return None
    return " ".join(text.split())


def clean_description(text: str):
    text = " ".join((text or "").split())
    if not text or text.upper().startswith("NONE"):
        return ""
    return text[:FIG_MAX_DESC_CHARS]


def run_vision(client: OpenAI, layout: dict, layout_path: Path, group: str, field: str,
               img_dir: Path, system: str, clean, note_fn, name: str, what: str,
               usage: Usage) -> None:
    """layout[group] 의 이미지 중 아직 처리하지 않은 것을 모델에 보내 field 에 결과를 저장."""
    records = layout.get(group, {})
    todo = [k for k, e in records.items() if e.get(field) is None and not e.get("failed")]
    if not todo:
        return
    kwargs = {}
    if VISION_REASONING:
        kwargs["reasoning_effort"] = VISION_REASONING

    def work(key: str):
        rec = records[key]
        try:
            data = (img_dir / rec["file"]).read_bytes()
            if not data:
                return key, None, None, True
            b64 = base64.b64encode(data).decode("ascii")
            content: list = []
            note = note_fn(rec)
            if note:
                content.append({"type": "text", "text": note})
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            )
            resp = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                **kwargs,
            )
            value = clean(resp.choices[0].message.content or "")
            return key, value, resp.usage, value is None
        except Exception as e:
            print(f"  {what} 실패 ({rec['file']}): {e}", flush=True)
            return key, None, None, False

    done = 0
    with ThreadPoolExecutor(max_workers=VISION_WORKERS) as pool:
        for key, value, use, failed in pool.map(work, todo):
            usage.add_chat(use)
            records[key][field] = value
            if failed:
                records[key]["failed"] = True
            done += 1
            if done % 25 == 0 or done == len(todo):
                save_json(layout_path, layout)
                print(f"  {name}: {what} {done}/{len(todo)}", flush=True)


# ---------------------------------------------------------------------------
# 3) GPT 청킹
# ---------------------------------------------------------------------------

CHUNK_SYSTEM = """You segment a technical document into retrieval chunks.

The user message contains consecutive lines of a PDF, each prefixed with a line number like "0012| text".
Return JSON only, in this form:
{"chunks": [{"start": <line number>, "id": "<number or empty>", "title": "<heading>", "skip": <true|false>}]}

Rules:
- "start" is the line number where a chunk begins. A chunk runs until the line before the next chunk's start.
- The first chunk must start at line 1. List chunks in ascending order of "start".
- One chunk is one self-contained unit: a numbered clause or sub-clause with its body text, or a heading line on its own. Keep a list with the sentence that introduces it, and keep notes and guidance notes with their clause.
- Start a new chunk at every numbered heading or clause (for example "3", "3.2", "3.2.1"), exactly at the line that begins with that number. Do not merge different clauses.
- A line "[[TABLE:n]] (...)" stands for a whole table. Start a chunk at the table caption line (for example "Table 5 ...") and keep the caption, the table line and the notes below the table in that chunk. If another table line follows that continues the same table on the next page, keep it in the same chunk.
- "[[EQ:n]]" stands for a displayed equation. Keep it in the chunk of the clause that introduces it, together with the symbol definitions that follow.
- A figure caption line (for example "Figure 3 ... [[FIG:n]]") is its own chunk. Keep notes printed directly under the caption with it.
- "id" is the clause, section, table or figure number exactly as printed (for example "3.2.1", "Table 5", "Figure 3"). For a line like "SECTION 2 TITLE" use "SECTION 2". Use "" if there is none.
- "title" is the heading text as printed, without the number. If the unit has no printed heading, give a few words describing its content. Keep the document's language.
- Set "skip" to true only for lines that carry no content: tables of contents, change logs, cover pages, leftover page headers or footers. Give such lines their own chunk.
- If the first lines continue the unit named in PREVIOUS (no new number before them), reuse its id and title for that first chunk.
- Do not output any text other than the JSON object."""


def call_json(client: OpenAI, model: str, system: str, user: str,
              reasoning: str, usage: Usage) -> dict:
    """JSON 객체를 돌려받는 호출. 파싱 실패 시 재시도."""
    kwargs = {}
    if reasoning:
        kwargs["reasoning_effort"] = reasoning
    last_error: Exception | None = None
    for _ in range(JSON_RETRIES):
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            **kwargs,
        )
        usage.add_chat(resp.usage)
        content = resp.choices[0].message.content or ""
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                return data
            last_error = ValueError("JSON 최상위가 객체가 아님")
        except json.JSONDecodeError as e:
            last_error = e
    raise RuntimeError(f"JSON 응답을 받지 못했습니다: {last_error}")


def normalize_spans(raw, n_lines: int) -> list[dict]:
    """GPT가 준 시작 줄 목록을 0-기반 연속 구간으로 정리.

    누락·중복·범위 초과가 있어도 전체 줄이 빠짐없이 한 구간에 속하도록 맞춘다.
    """
    items: list[dict] = []
    seen: set[int] = set()
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                start = int(item.get("start")) - 1
            except (TypeError, ValueError):
                continue
            if start < 0 or start >= n_lines or start in seen:
                continue
            seen.add(start)
            items.append({
                "start": start,
                "id": str(item.get("id") or "").strip(),
                "title": str(item.get("title") or "").strip(),
                "skip": bool(item.get("skip", False)),
                "cont": False,
            })
    items.sort(key=lambda x: x["start"])
    if not items:
        items = [{"start": 0, "id": "", "title": "", "skip": False, "cont": False}]
    items[0]["start"] = 0
    for i, item in enumerate(items):
        nxt = items[i + 1]["start"] if i + 1 < len(items) else n_lines
        item["end"] = nxt - 1
    return items


def align_starts(spans: list[dict], lines: list[list]) -> list[dict]:
    """청크 시작을 조항 번호가 적힌 줄로 맞춘다.

    번호 줄보다 앞에 붙은 줄은 앞 조항의 끝부분이므로 앞 구간으로 넘긴다.
    """
    out: list[dict] = []
    for span in spans:
        sid = span["id"]
        if out and sid and not span["skip"] and not starts_with_id(lines[span["start"]][1], sid):
            limit = min(span["start"] + 3, span["end"])
            for j in range(span["start"] + 1, limit + 1):
                if starts_with_id(lines[j][1], sid):
                    prev = out[-1]
                    if prev["skip"]:
                        out.append({
                            "start": span["start"], "end": j - 1, "id": "", "title": "",
                            "skip": False, "cont": True,
                        })
                    else:
                        prev["end"] = j - 1
                    span["start"] = j
                    break
        out.append(span)
    return out


def display_line(text: str, tables: dict) -> str:
    """GPT에 보여 줄 줄 텍스트. 표 자리에는 크기와 첫 행을 덧붙인다."""
    def repl(m):
        t = tables.get(m.group(1))
        if not t:
            return m.group(0)
        grid = t["grid"]
        first = " | ".join(c["t"] for c in grid[0] if c)[:120]
        return f"{m.group(0)} (table, {len(grid)} rows x {len(grid[0])} columns; first row: {first})"
    return TABLE_RE.sub(repl, text)


def segment(client: OpenAI, lines: list[list], previous: dict | None, tables: dict,
            usage: Usage) -> list[dict]:
    """줄 목록([쪽, 텍스트])을 GPT로 구간 분할."""
    numbered = "\n".join(
        f"{i + 1:04d}| {display_line(text, tables)}" for i, (_, text) in enumerate(lines)
    )
    if previous:
        prev = f'PREVIOUS: id="{previous.get("id", "")}" title="{previous.get("title", "")}"'
    else:
        prev = "PREVIOUS: none"
    user = f"{prev}\n\nLINES:\n{numbered}"
    data = call_json(client, CHUNK_MODEL, CHUNK_SYSTEM, user, CHUNK_REASONING, usage)
    spans = normalize_spans(data.get("chunks"), len(lines))
    return align_starts(spans, lines)


def segment_pdf(client: OpenAI, pdf_path: Path, layout: dict, cache_dir: Path, window: int,
                usage: Usage) -> list[dict]:
    """PDF 전체를 구간(unit)으로 분할. 진행 상황을 캐시에 저장해 중단 후 이어서 실행 가능."""
    stat = pdf_path.stat()
    cache_path = cache_dir / f"{pdf_path.stem}.units.json"
    sig = {
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "model": CHUNK_MODEL,
        "window": window,
        "version": LAYOUT_VERSION,
    }
    state = None
    if cache_path.exists():
        state = load_json(cache_path)
        if any(state.get(k) != v for k, v in sig.items()):
            state = None
    if state is None:
        state = dict(sig)
        state.update({"next_page": 0, "carry": [], "previous": None, "units": [], "done": False})
    if state["done"]:
        print(f"  {pdf_path.name}: 청킹 캐시 사용 (구간 {len(state['units'])}개)")
        return state["units"]

    pages = layout["pages"]
    tables = layout["tables"]
    n_pages = len(pages)
    source = pdf_path.name
    while state["next_page"] < n_pages:
        start_page = state["next_page"]
        end_page = min(start_page + window, n_pages)
        new_lines = [[p + 1, ln] for p in range(start_page, end_page) for ln in pages[p]]
        lines = state["carry"] + new_lines
        is_last = end_page == n_pages
        carry: list[list] = []

        if lines:
            spans = segment(client, lines, state["previous"], tables, usage)
            body = spans
            if not is_last:
                # 마지막 구간은 다음 쪽으로 이어질 수 있으므로 다음 호출로 넘김
                last = spans[-1]
                body = spans[:-1]
                if not last["skip"]:
                    carry = lines[last["start"]:last["end"] + 1]
                    if len(carry) > MAX_CARRY_LINES:
                        body = spans
                        carry = []
            for span in body:
                if span["skip"]:
                    continue
                state["units"].append({
                    "id": span["id"],
                    "title": span["title"],
                    "cont": span["cont"],
                    "lines": lines[span["start"]:span["end"] + 1],
                })
                if not span["cont"]:
                    state["previous"] = {"id": span["id"], "title": span["title"]}

        state["carry"] = carry
        state["next_page"] = end_page
        save_json(cache_path, state)
        print(f"  {source}: 청킹 {end_page}/{n_pages}쪽, 구간 {len(state['units'])}개", flush=True)

    state["done"] = True
    state["carry"] = []
    save_json(cache_path, state)
    return state["units"]


# ---------------------------------------------------------------------------
# 4) 후처리: 구간 -> 청크
# ---------------------------------------------------------------------------

def merge_units(units: list[dict]) -> list[dict]:
    """쪽 경계 등에서 나뉜 같은 조항의 구간을 합친다."""
    out: list[dict] = []
    for u in units:
        if not u["lines"]:
            continue
        first = u["lines"][0][1]
        fresh = bool(TOP_RE.match(first)) or bool(u["id"] and starts_with_id(first, u["id"]))
        same = bool(out) and bool(u["id"]) and u["id"] == out[-1]["id"]
        if out and not fresh and (u.get("cont") or same):
            out[-1]["lines"] = out[-1]["lines"] + u["lines"]
            continue
        out.append({"id": u["id"], "title": u["title"], "lines": list(u["lines"])})
    return out


def _norm_words(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


def _has_marker(text: str) -> bool:
    return bool(TABLE_RE.search(text) or EQ_RE.search(text) or FIG_RE.search(text))


def is_heading_only(unit: dict, text: str) -> bool:
    """본문 없이 제목만 있는 구간인지. 표·수식·그림이 붙은 구간은 제외."""
    if _has_marker(text):
        return False
    if count_tokens(text) > 40:
        return False
    body = _norm_words(text)
    return body in (_norm_words(unit["id"] + unit["title"]), _norm_words(unit["title"]))


def split_long_line(text: str) -> list[str]:
    """한 줄이 토큰 한도를 넘는 경우 글자 수 기준으로 자름."""
    if count_tokens(text) <= MAX_CHUNK_TOKENS:
        return [text]
    size = MAX_CHUNK_TOKENS * 2
    return [text[i:i + size] for i in range(0, len(text), size)]


def unit_pieces(lines: list[list], layout: dict, sec: str, eq_files: list,
                figs: list) -> list[tuple]:
    """구간의 줄을 (시작 쪽, 끝 쪽, 텍스트) 조각으로 변환.

    표는 HTML, 수식은 LaTeX 로 치환하고, 그림 표식은 지운 뒤 그림 설명을 덧붙인다.
    """
    equations = layout["equations"]
    tables = layout["tables"]
    figures = layout.get("figures", {})

    def eq_sub(inline: bool):
        def fn(m):
            e = equations.get(m.group(1))
            if e is None:
                return ""
            latex = e.get("latex")
            if latex is None:
                eq_files.append(e["file"])
                return f"[수식: 원문 p.{e['page']} 참조]"
            if latex == "":
                return ""
            eq_files.append(e["file"])
            return f"${latex}$" if inline else f"$${latex}$$"
        return fn

    raw: list = []
    for page, text in lines:
        pos = 0
        for m in TABLE_RE.finditer(text):
            before = text[pos:m.start()].strip()
            if before:
                raw.append(("text", page, before))
            t = tables.get(m.group(1))
            if t:
                raw.append(("table", page, {"grid": t["grid"], "x": t.get("x")}))
            pos = m.end()
        rest = text[pos:].strip()
        if rest:
            raw.append(("text", page, rest))

    merged: list = []
    for kind, page, val in raw:
        if kind == "table" and merged and merged[-1][0] == "table":
            joined = merge_tables(merged[-1][3], val)
            if joined is not None:
                merged[-1] = ("table", merged[-1][1], page, joined)
                continue
        merged.append((kind, page, page, val))

    pieces: list[tuple] = []
    for kind, p0, p1, val in merged:
        if kind == "table":
            cell_fn = eq_sub(True)
            for part in table_pieces(val["grid"], lambda s: EQ_RE.sub(cell_fn, s)):
                pieces.append((p0, p1, part))
            continue

        here: list = []

        def fig_fn(m):
            f = figures.get(m.group(1))
            if f:
                here.append(f)
            return ""

        s = FIG_RE.sub(fig_fn, val)
        s = EQ_RE.sub(eq_sub(False), s).strip()
        if s:
            for part in split_long_line(s):
                pieces.append((p0, p1, part))
        for f in here:
            figs.append({
                "file": f["file"],
                "caption": " ".join(x for x in (sec, f.get("caption", "")) if x),
            })
            if f.get("desc"):
                pieces.append((p0, p1, f"[그림 설명, 자동 생성] {f['desc']}"))
    return pieces


def make_chunks(base: dict, lines: list[list], layout: dict) -> list[dict]:
    """한 구간을 청크로 변환. 토큰 한도를 넘으면 여러 청크로 나눔."""
    eq_files: list = []
    figs: list = []
    pieces = unit_pieces(lines, layout, base.get("sec", ""), eq_files, figs)
    files = list(dict.fromkeys(eq_files))

    chunks: list[dict] = []
    buf: list[tuple] = []
    buf_tokens = 0

    def flush() -> None:
        nonlocal buf, buf_tokens
        if not buf:
            return
        chunk = dict(base)
        chunk["page_start"] = buf[0][0]
        chunk["page_end"] = buf[-1][1]
        chunk["text"] = "\n".join(t for _, _, t in buf)
        if files:
            chunk["equations"] = list(files)
        if figs:
            chunk["figures"] = list(figs)
        chunks.append(chunk)
        buf = []
        buf_tokens = 0

    for p0, p1, text in pieces:
        t = count_tokens(text) + 1
        if buf and buf_tokens + t > MAX_CHUNK_TOKENS:
            flush()
        buf.append((p0, p1, text))
        buf_tokens += t
    flush()

    if len(chunks) > 1:
        for i, c in enumerate(chunks):
            c["part"] = i + 1
    return chunks


def link_figures(chunks: list[dict]) -> None:
    """본문에서 "Figure N" 을 인용한 청크에 같은 섹션의 그림을 연결한다."""
    fig_map: dict = {}
    for c in chunks:
        m = FIG_CAP_RE.match(c["text"])
        if m and c.get("figures"):
            fig_map[(c.get("sec", ""), m.group(2))] = list(c["figures"])
    if not fig_map:
        return
    for c in chunks:
        own = {f["file"] for f in c.get("figures", [])}
        for num in dict.fromkeys(FIG_REF_RE.findall(c["text"])):
            for f in fig_map.get((c.get("sec", ""), num), []):
                if f["file"] not in own:
                    c.setdefault("figures", []).append(f)
                    own.add(f["file"])


def finalize(units: list[dict], layout: dict, source: str) -> list[dict]:
    """구간 목록을 최종 청크로. 섹션 경로와 조항 표기(ref)를 붙이고 제목만 있는 구간은 뺀다."""
    prefixes = layout.get("prefix", [])
    chunks: list[dict] = []
    top = ""
    top_title = ""
    stack: dict = {}

    for unit in merge_units(units):
        lines = unit["lines"]
        text = "\n".join(t for _, t in lines)
        first = lines[0][1]
        page = lines[0][0]
        uid = unit["id"]
        title = unit["title"]
        heading_only = False
        ancestors: list = []
        ref_id = ""
        m = TOP_RE.match(first)

        if m:
            top = f"{TOP_ABBR[m.group(1)]}{m.group(2)}"
            stack = {}
            if count_tokens(text) <= 40 and not _has_marker(text):
                top_title = " ".join(text.split())[m.end():].strip() or title
                continue
            top_title = title
        elif NUM_ID_RE.match(uid):
            depth = uid.count(".") + 1
            ancestors = [
                stack[d][1] for d in sorted(stack)
                if d < depth and uid.startswith(stack[d][0] + ".") and stack[d][1]
            ]
            stack = {d: v for d, v in stack.items() if d < depth}
            stack[depth] = (uid, title)
            heading_only = is_heading_only(unit, text)
            ref_id = f"[{uid}]"
        else:
            ancestors = [stack[d][1] for d in sorted(stack) if stack[d][1]]
            heading_only = is_heading_only(unit, text)
            ref_id = uid

        if heading_only:
            continue

        page_prefix = prefixes[page - 1] if 0 < page <= len(prefixes) else ""
        sec = " ".join(x for x in (page_prefix, top) if x)
        ref = " ".join(x for x in (sec, ref_id) if x)
        path = " > ".join(x for x in [top_title] + ancestors if x)
        base = {
            "source": source, "ref": ref, "sec": sec, "id": uid, "title": title, "path": path,
        }
        chunks.extend(make_chunks(base, lines, layout))

    link_figures(chunks)
    return chunks


def process_pdf(client: OpenAI, pdf_path: Path, index_dir: Path, window: int,
                use_equations: bool, use_figure_text: bool, usage: Usage) -> list[dict]:
    """PDF 하나를 청크 목록으로."""
    cache_dir = index_dir / "cache"
    eq_dir = index_dir / "equations"
    fig_dir = index_dir / "figures"
    name = pdf_path.name
    layout, layout_path = get_layout(pdf_path, cache_dir, eq_dir, fig_dir)
    if sum(len(p) for p in layout["pages"]) == 0:
        print(f"  {name}: 추출된 텍스트가 없습니다 (스캔 PDF일 수 있음). 건너뜁니다.")
        return []
    print(
        f"  {name}: 표 {len(layout['tables'])}개, 수식 후보 {len(layout['equations'])}개, "
        f"그림 {len(layout.get('figures', {}))}개"
    )
    if use_equations:
        run_vision(client, layout, layout_path, "equations", "latex", eq_dir, EQ_SYSTEM,
                   clean_latex, lambda rec: "", name, "수식 변환", usage)
    if use_figure_text:
        run_vision(client, layout, layout_path, "figures", "desc", fig_dir, FIG_SYSTEM,
                   clean_description, lambda rec: f"Caption: {rec.get('caption', '')}",
                   name, "그림 설명", usage)
    units = segment_pdf(client, pdf_path, layout, cache_dir, window, usage)
    chunks = finalize(units, layout, name)
    n_eq = sum(1 for e in layout["equations"].values() if e.get("latex"))
    n_fig = sum(1 for c in chunks if FIG_CAP_RE.match(c["text"]) and c.get("figures"))
    print(f"  {name}: 청크 {len(chunks)}개, LaTeX 변환된 수식 {n_eq}개, 그림 청크 {n_fig}개")
    return chunks


# ---------------------------------------------------------------------------
# 5) 임베딩과 인덱스
# ---------------------------------------------------------------------------

def embedding_text(chunk: dict) -> str:
    """임베딩용 텍스트. HTML 태그는 빼고 조항 표기와 경로를 앞에 붙인다."""
    body = html.unescape(TAG_RE.sub(" ", chunk["text"]))
    body = re.sub(r"[ \t]+", " ", body)
    head = " ".join(
        x for x in (chunk.get("ref", ""), chunk.get("path", ""), chunk.get("title", "")) if x
    )
    return f"{head}\n{body}" if head else body


def embed_texts(client: OpenAI, texts: list[str], usage: Usage) -> np.ndarray:
    """텍스트 목록을 임베딩하고 길이 1로 정규화."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        usage.add_embed(resp.usage)
        ordered = sorted(resp.data, key=lambda d: d.index)
        vectors.extend(d.embedding for d in ordered)
        if len(texts) > EMBED_BATCH:
            print(f"  임베딩 {min(i + EMBED_BATCH, len(texts))}/{len(texts)}", flush=True)
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def collect_pdfs(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            found.extend(sorted(path.rglob("*.pdf")))
        elif path.is_file() and path.suffix.lower() == ".pdf":
            found.append(path)
        else:
            sys.exit(f"PDF 파일 또는 폴더가 아닙니다: {p}")
    if not found:
        sys.exit("PDF 파일을 찾지 못했습니다.")
    stems = [f.stem for f in found]
    dup = {s for s in stems if stems.count(s) > 1}
    if dup:
        sys.exit(f"파일 이름이 겹칩니다 (캐시 충돌): {', '.join(sorted(dup))}")
    return found


def build_index(paths: list[str], index_dir: Path, window: int, use_equations: bool,
                use_figure_text: bool) -> None:
    client = make_client()
    usage = Usage()
    pdfs = collect_pdfs(paths)
    index_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("cache", "equations", "figures"):
        (index_dir / sub).mkdir(exist_ok=True)

    print(f"구축 시작: PDF {len(pdfs)}개, 청킹 모델 {CHUNK_MODEL}")
    chunks: list[dict] = []
    for pdf in pdfs:
        chunks.extend(
            process_pdf(client, pdf, index_dir, window, use_equations, use_figure_text, usage)
        )
    if not chunks:
        sys.exit("생성된 청크가 없습니다.")

    print(f"임베딩 시작: 청크 {len(chunks)}개, 모델 {EMBED_MODEL}")
    vectors = embed_texts(client, [embedding_text(c) for c in chunks], usage)

    np.save(index_dir / "vectors.npy", vectors)
    save_json(index_dir / "chunks.json", chunks)
    save_json(index_dir / "meta.json", {
        "embedding_model": EMBED_MODEL,
        "chunk_model": CHUNK_MODEL,
        "dimensions": int(vectors.shape[1]),
        "chunks": len(chunks),
        "files": [p.name for p in pdfs],
        "layout_version": LAYOUT_VERSION,
        "built_at": datetime.now().isoformat(timespec="seconds"),
    })
    print(f"완료: {index_dir} (청크 {len(chunks)}개)")
    print(usage.report())


def load_index(index_dir: Path) -> tuple[np.ndarray, list[dict]]:
    for name in ("vectors.npy", "chunks.json", "meta.json"):
        if not (index_dir / name).exists():
            sys.exit(f"인덱스 파일이 없습니다: {index_dir / name}. 먼저 build를 실행하세요.")
    meta = load_json(index_dir / "meta.json")
    if meta.get("embedding_model") != EMBED_MODEL:
        sys.exit(
            f"임베딩 모델 불일치: 인덱스는 {meta.get('embedding_model')}, "
            f"현재 설정은 {EMBED_MODEL}. PDFRAG_EMBED_MODEL을 맞추거나 다시 build하세요."
        )
    vectors = np.load(index_dir / "vectors.npy")
    chunks = load_json(index_dir / "chunks.json")
    if len(chunks) != vectors.shape[0]:
        sys.exit("인덱스가 손상되었습니다 (벡터 수와 청크 수가 다름). 다시 build하세요.")
    return vectors, chunks


# ---------------------------------------------------------------------------
# 6) 검색과 답변
# ---------------------------------------------------------------------------

ANSWER_SYSTEM = """당신은 기술 문서 질의응답 도우미다.

- '근거'로 주어진 내용만 사용해 답한다. 근거에 없는 내용은 추측하지 않는다.
- 각 주장 뒤에 사용한 근거 번호를 [1], [2] 형식으로 적는다. 조항을 언급할 때는 근거 머리줄에 적힌 조항 표기(예: Sec.2 [3.4])를 그대로 쓴다.
- 근거의 표는 HTML, 수식은 LaTeX($$...$$)로 주어진다. 수식을 인용할 때는 LaTeX를 고치지 말고 그대로 $$...$$ 안에 적는다.
- 답변 안의 수식과 기호는 문장 속에서는 $...$, 따로 떼어 쓸 때는 $$...$$ 로만 감싼다. \\( \\), \\[ \\] 는 화면에 표시되지 않으므로 쓰지 않는다.
- 표나 그림에서 가져온 내용은 그 이름(예: Sec.3 Table 2, Figure 1)을 답변에 적는다.
- 표의 '-' 나 빈칸은 근거에 적힌 그대로 전하고, 그 뜻을 근거에 없는 말로 풀이하지 않는다.
- 수치, 단위, 조항 번호는 근거에 적힌 그대로 쓴다.
- 질문이 계산을 요구하고 필요한 값이 질문에 모두 주어졌으면, 근거의 식에 대입해 최종 값까지 계산한다. 다음 순서로 적는다: (1) 적용한 식과 그 식을 고른 조건(범위, 경우), (2) 값을 대입한 식, (3) 결과와 단위. 중간 계산을 건너뛰지 않는다.
- 계산에는 사용자가 질문에서 준 값과 근거에 적힌 상수·계수만 쓴다. 값이 부족하면 가정하거나 예시 값을 넣지 말고, 계산하지 않은 채 어떤 값이 더 필요한지 알려 준다.
- 단위를 바꿔야 하면 환산 과정을 적는다. 식에 쓰는 단위는 근거에 적힌 기호 정의를 따른다.
- 계산 결과를 낸 답변의 끝에는, 식이 원문 수식 이미지를 자동 변환한 것이므로 원문과 대조하라는 한 문장을 덧붙인다.
- '[수식: 원문 p.N 참조]'로 표시된 수식은 내용을 알 수 없으므로 원문의 해당 쪽을 확인하라고 안내한다.
- 근거에 '관련 그림'이 적혀 있으면 사용자 화면에 그 그림이 함께 표시된다. 그림이 답에 도움이 되면 그림 이름(예: Figure 1)을 언급해 사용자가 그림을 보도록 안내한다.
- '[그림 설명, 자동 생성]'은 그림을 모델이 읽어 쓴 설명이라 틀릴 수 있다. 이 설명에만 근거한 내용은 그림에서 직접 확인하라고 덧붙인다.
- 근거에서 답을 찾을 수 없으면 문서에서 찾지 못했다고 답하고, 관련성이 가장 높은 근거가 무엇인지 알려 준다.
- 질문과 같은 언어로 답한다."""


def search(client: OpenAI, vectors: np.ndarray, chunks: list[dict], question: str,
           k: int, usage: Usage) -> list[tuple[float, dict]]:
    qv = embed_texts(client, [question], usage)[0]
    scores = vectors @ qv
    k = min(k, len(chunks))
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), chunks[int(i)]) for i in top]


def label(chunk: dict) -> str:
    pages = (
        f"p.{chunk['page_start']}"
        if chunk["page_start"] == chunk["page_end"]
        else f"p.{chunk['page_start']}-{chunk['page_end']}"
    )
    ref = chunk.get("ref") or chunk.get("id", "")
    head = " ".join(x for x in (ref, chunk.get("title", "")) if x)
    parts = [chunk["source"], pages]
    if head:
        parts.append(head)
    return " | ".join(parts)


def build_context(hits: list[tuple[float, dict]]) -> str:
    blocks = []
    for n, (_, chunk) in enumerate(hits, start=1):
        head = f"[{n}] {label(chunk)}"
        if chunk.get("path"):
            head += f"\n위치: {chunk['path']}"
        if chunk.get("figures"):
            head += "\n관련 그림: " + "; ".join(f["caption"] for f in chunk["figures"])
        blocks.append(f"{head}\n{chunk['text']}")
    return "\n\n".join(blocks)


def hit_figures(hits: list[tuple[float, dict]]) -> list[dict]:
    """검색 결과에 연결된 그림 목록 (중복 제거, 순서 유지)."""
    out: list[dict] = []
    seen: set = set()
    for _, chunk in hits:
        for f in chunk.get("figures", []):
            if f["file"] not in seen:
                seen.add(f["file"])
                out.append(f)
    return out


def answer(client: OpenAI, question: str, hits: list[tuple[float, dict]],
           history: list[dict], usage: Usage) -> str:
    """답변을 스트리밍으로 출력하고 전체 텍스트를 반환."""
    user = f"근거:\n{build_context(hits)}\n\n질문: {question}"
    messages = [{"role": "system", "content": ANSWER_SYSTEM}] + history + [
        {"role": "user", "content": user}
    ]
    kwargs = {}
    if ANSWER_REASONING:
        kwargs["reasoning_effort"] = ANSWER_REASONING
    stream = client.chat.completions.create(
        model=ANSWER_MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        **kwargs,
    )
    parts: list[str] = []
    for event in stream:
        if getattr(event, "usage", None):
            usage.add_chat(event.usage)
        if not event.choices:
            continue
        delta = event.choices[0].delta.content
        if delta:
            parts.append(delta)
            print(delta, end="", flush=True)
    print()
    return "".join(parts)


def print_sources(hits: list[tuple[float, dict]], index_dir: Path) -> None:
    print("\n근거 목록")
    for n, (score, chunk) in enumerate(hits, start=1):
        print(f"  [{n}] {label(chunk)} (유사도 {score:.3f})")
    figs = hit_figures(hits)
    if figs:
        print("\n관련 그림")
        for f in figs:
            print(f"  {f['caption']}: {index_dir / 'figures' / f['file']}")


# ---------------------------------------------------------------------------
# 명령
# ---------------------------------------------------------------------------

def cmd_build(args) -> None:
    build_index(
        args.paths, Path(args.index), args.window,
        not args.no_equations, not args.no_figure_text,
    )


def cmd_search(args) -> None:
    client = make_client()
    usage = Usage()
    vectors, chunks = load_index(Path(args.index))
    hits = search(client, vectors, chunks, args.question, args.k, usage)
    for n, (score, chunk) in enumerate(hits, start=1):
        print(f"[{n}] {label(chunk)} (유사도 {score:.3f})")
        print(chunk["text"])
        print()


def cmd_ask(args) -> None:
    client = make_client()
    usage = Usage()
    index_dir = Path(args.index)
    vectors, chunks = load_index(index_dir)
    hits = search(client, vectors, chunks, args.question, args.k, usage)
    answer(client, args.question, hits, [], usage)
    print_sources(hits, index_dir)
    print(usage.report())


def cmd_chat(args) -> None:
    client = make_client()
    usage = Usage()
    index_dir = Path(args.index)
    vectors, chunks = load_index(index_dir)
    history: list[dict] = []
    print(f"청크 {len(chunks)}개 로드. 종료하려면 exit 입력.")
    while True:
        try:
            question = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break
        hits = search(client, vectors, chunks, question, args.k, usage)
        print()
        reply = answer(client, question, hits, history, usage)
        print_sources(hits, index_dir)
        # 이전 턴은 질문과 답변만 유지 (근거 본문은 다시 보내지 않음)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": reply})
        history = history[-HISTORY_TURNS * 2:]
    print(usage.report())


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF 청킹 + GPT 문답")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="PDF로 인덱스 생성")
    p.add_argument("paths", nargs="+", help="PDF 파일 또는 폴더")
    p.add_argument("--index", default="index", help="인덱스 폴더 (기본 index)")
    p.add_argument("--window", type=int, default=WINDOW_PAGES, help="한 번에 보낼 쪽 수")
    p.add_argument("--no-equations", action="store_true",
                   help="수식 이미지의 LaTeX 변환을 건너뜀 (수식 자리는 원문 쪽 번호로 표시)")
    p.add_argument("--no-figure-text", action="store_true",
                   help="그림 설명문 작성을 건너뜀 (그림 이미지는 그대로 저장·표시)")
    p.set_defaults(func=cmd_build)

    for name, func, text in (
        ("ask", cmd_ask, "질문 1건에 답변"),
        ("search", cmd_search, "검색 결과만 출력"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("question")
        p.add_argument("--index", default="index")
        p.add_argument("-k", type=int, default=TOP_K, help="사용할 청크 수")
        p.set_defaults(func=func)

    p = sub.add_parser("chat", help="터미널 대화")
    p.add_argument("--index", default="index")
    p.add_argument("-k", type=int, default=TOP_K)
    p.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
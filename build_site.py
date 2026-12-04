"""GitHub Pages 용 정적 사이트 만들기.

    python build_site.py --index index --pdfs pdfs --out _site

만드는 것 (out/)
    index.html, app.js, style.css   site/ 폴더의 화면 파일 복사
    data/config.json                모델 이름, 답변 지시문, 문서 목록 등 화면 설정
    data/chunks.json                청크 (화면에 필요한 항목만)
    data/vectors.i8                 임베딩 벡터 (int8, 행 순서는 chunks.json 과 같음)
    clips/<키>-<n>.png              조항 원문 이미지 (PDF 에서 조항 부분만 잘라 냄)
    figures/                        그림 이미지 (index/figures 복사)
    pdfs/                           원문 PDF ("원문 PDF 열기" 링크용)

조항 원문 이미지 이름은 clause_key() 로 정한다. ask_issue.py 도 같은 함수로 주소를 만들어
Issue 댓글에 이미지를 넣는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import pdfrag

try:
    import pymupdf
except ImportError:  # 오래된 PyMuPDF
    import fitz as pymupdf

ROOT = Path(__file__).resolve().parent
SITE_SRC = ROOT / "site"

CLIP_DPI = 110
CLIP_MAX_PAGES = 3      # 여러 쪽에 걸친 조항은 앞 3쪽까지만
CLIP_PAD_TOP = 4.0      # 조항 첫 줄 위 여백 (pt)
CLIP_SIDE = 36.0        # 좌우 여백 (pt). 오른쪽 가장자리의 세로 쪽 표시를 잘라 낸다.
SEARCH_CHARS = 60       # 쪽에서 찾을 조항 첫 줄 길이


# ---------------------------------------------------------------------------
# 조항 원문 이미지: 이름과 개수 (ask_issue.py 와 공유)
# ---------------------------------------------------------------------------

def clause_key(chunk: dict) -> str:
    """청크 내용으로 정하는 이미지 이름. 인덱스를 다시 만들어도 같은 조항이면 같은 이름."""
    raw = f"{chunk['source']}|{chunk['page_start']}|{chunk['text']}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def has_clip(chunk: dict) -> bool:
    """그림 조항은 제목이 그림 아래에 있어 잘라 내기 어려우므로, 그림 이미지로 대신한다."""
    return not str(chunk.get("id", "")).startswith("Figure")


def clip_count(chunk: dict) -> int:
    if not has_clip(chunk):
        return 0
    return min(chunk["page_end"] - chunk["page_start"] + 1, CLIP_MAX_PAGES)


def clip_names(chunk: dict) -> list[str]:
    key = clause_key(chunk)
    return [f"{key}-{n}.png" for n in range(clip_count(chunk))]


# ---------------------------------------------------------------------------
# 조항 위치 찾기와 잘라 내기
# ---------------------------------------------------------------------------

def first_line(chunk: dict) -> str:
    for line in chunk["text"].split("\n"):
        line = line.strip()
        if line and not line.startswith(("$$", "<table")):
            return line[:SEARCH_CHARS]
    return ""


def find_top(page, text: str, below: float = 0.0) -> float | None:
    """쪽에서 text 가 처음 나오는 y (below 아래에서). 못 찾으면 None."""
    if not text:
        return None
    hits = [r.y0 for r in page.search_for(text) if r.y0 >= below - 1]
    if not hits and len(text) > 25:
        hits = [r.y0 for r in page.search_for(text[:25]) if r.y0 >= below - 1]
    return min(hits) if hits else None


_page_info: dict = {}


def page_info(page) -> tuple[float, list]:
    """(본문 오른쪽 한계 x, 그려진 요소 상자 목록). 쪽마다 한 번만 계산한다.
    DNV 규칙은 쪽 오른쪽 가장자리에 세로 글자(섹션 표시)가 있어 그 앞에서 자른다."""
    key = (page.parent.name, page.number)
    if key in _page_info:
        return _page_info[key]
    w = page.rect.width
    right = w - CLIP_SIDE
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            dx, dy = line["dir"]
            if abs(dy) > 0.5 and line["bbox"][0] > w * 0.8:
                right = min(right, line["bbox"][0] - 3)
    boxes = [pymupdf.Rect(r) for _, r in page.get_bboxlog()]
    boxes = [r for r in boxes if r.x1 <= right + 1 and r.width < w * 0.98]
    _page_info.clear() if len(_page_info) > 64 else None
    _page_info[key] = (right, boxes)
    return right, boxes


def chunk_clips(doc, chunk: dict, next_chunk: dict | None) -> list[tuple[int, pymupdf.Rect]]:
    """(쪽 번호, 잘라 낼 영역) 목록. 쪽의 머리글·바닥글과 아래쪽 빈 공간은 뺀다."""
    first = chunk["page_start"]
    last = chunk["page_end"]
    pages = list(range(first, min(last, first + CLIP_MAX_PAGES - 1) + 1))
    out = []
    for p in pages:
        page = doc[p - 1]
        h = page.rect.height
        top, bottom = h * pdfrag.MARGIN_TOP, h * pdfrag.MARGIN_BOTTOM
        if p == first:
            y = find_top(page, first_line(chunk))
            if y is not None:
                top = max(top, y - CLIP_PAD_TOP)
        if p == last and next_chunk and next_chunk["source"] == chunk["source"] \
                and next_chunk["page_start"] == p:
            y = find_top(page, first_line(next_chunk), below=top + 2)
            if y is not None:
                bottom = min(bottom, y - 2)
        if bottom - top < 12:  # 다음 조항을 잘못 찾은 경우
            bottom = h * pdfrag.MARGIN_BOTTOM
        right, boxes = page_info(page)
        inside = [r.y1 for r in boxes if r.y0 >= top - 1 and r.y1 <= bottom + 1 and r.height > 0]
        if inside:
            bottom = min(bottom, max(inside) + 4)
        out.append((p, pymupdf.Rect(CLIP_SIDE, top, right, max(bottom, top + 12))))
    return out


def render_clips(pdf_dir: Path, chunks: list[dict], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs: dict[str, object] = {}
    stats = {"chunks": 0, "images": 0, "bytes": 0, "missing_pdf": 0}
    for i, chunk in enumerate(chunks):
        names = clip_names(chunk)
        if not names:
            continue
        src = chunk["source"]
        if src not in docs:
            path = pdf_dir / src
            docs[src] = pymupdf.open(path) if path.is_file() else None
        doc = docs[src]
        if doc is None:
            stats["missing_pdf"] += 1
            continue
        nxt = chunks[i + 1] if i + 1 < len(chunks) else None
        for name, (p, clip) in zip(names, chunk_clips(doc, chunk, nxt)):
            target = out_dir / name
            if not target.exists():
                doc[p - 1].get_pixmap(dpi=CLIP_DPI, clip=clip).save(target)
            stats["images"] += 1
            stats["bytes"] += target.stat().st_size
        stats["chunks"] += 1
        if stats["chunks"] % 1000 == 0:
            print(f"  조항 이미지 {stats['chunks']:,}건", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 사이트 데이터
# ---------------------------------------------------------------------------

WEB_FIELDS = ("source", "ref", "sec", "id", "title", "path", "page_start", "page_end",
              "text", "figures")


def web_chunks(chunks: list[dict]) -> list[dict]:
    out = []
    for c in chunks:
        item = {k: c[k] for k in WEB_FIELDS if c.get(k) not in (None, "", [])}
        item["clips"] = clip_names(c)
        out.append(item)
    return out


def quantize(vectors: np.ndarray) -> tuple[np.ndarray, float]:
    """int8 로 줄인다. 원래 값 = int8 값 * scale. 상위 8건 검색 결과는 약 99% 같다."""
    scale = float(np.abs(vectors).max()) / 127.0
    return np.round(vectors / scale).astype(np.int8), scale


def site_config(meta: dict, n: int, dims: int, scale: float) -> dict:
    return {
        "embedding_model": meta.get("embedding_model", pdfrag.EMBED_MODEL),
        "answer_model": pdfrag.ANSWER_MODEL,
        "answer_reasoning": pdfrag.ANSWER_REASONING,
        "answer_system": pdfrag.ANSWER_SYSTEM,
        "top_k": pdfrag.TOP_K,
        "history_turns": pdfrag.HISTORY_TURNS,
        "chunks": n,
        "dims": dims,
        "scale": scale,
        "files": meta.get("files", []),
        "built_at": meta.get("built_at", ""),
        "site_built_at": datetime.now().isoformat(timespec="seconds"),
    }


def build(index_dir: Path, pdf_dir: Path, out: Path, limit: int | None) -> None:
    t0 = time.time()
    vectors, chunks = pdfrag.load_index(index_dir)
    meta = pdfrag.load_json(index_dir / "meta.json")
    if limit:
        vectors, chunks = vectors[:limit], chunks[:limit]

    out.mkdir(parents=True, exist_ok=True)
    for f in SITE_SRC.iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)
    (out / ".nojekyll").write_text("")

    data = out / "data"
    data.mkdir(exist_ok=True)
    q, scale = quantize(np.asarray(vectors, dtype=np.float32))
    (data / "vectors.i8").write_bytes(q.tobytes())
    pdfrag.save_json(data / "chunks.json", web_chunks(chunks))
    pdfrag.save_json(data / "config.json", site_config(meta, len(chunks), q.shape[1], scale))
    print(f"데이터: 청크 {len(chunks):,}개, 벡터 {q.nbytes / 1e6:.1f} MB")

    fig_src = index_dir / "figures"
    if fig_src.is_dir():
        shutil.copytree(fig_src, out / "figures", dirs_exist_ok=True)

    # 원문 PDF (화면의 "원문 PDF 열기" 링크용)
    (out / "pdfs").mkdir(exist_ok=True)
    for name in sorted({c["source"] for c in chunks}):
        if (pdf_dir / name).is_file():
            shutil.copy2(pdf_dir / name, out / "pdfs" / name)

    stats = render_clips(pdf_dir, chunks, out / "clips")
    print(
        f"조항 이미지: {stats['images']:,}장, {stats['bytes'] / 1e6:.1f} MB "
        f"(PDF 없음 {stats['missing_pdf']}건)"
    )
    if stats["missing_pdf"]:
        print(f"경고: {pdf_dir} 에 없는 PDF 가 있어 일부 조항 이미지를 만들지 못했습니다.", file=sys.stderr)
    print(f"완료: {out} ({time.time() - t0:.0f}초)")


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Pages 용 정적 사이트 만들기")
    parser.add_argument("--index", default="index")
    parser.add_argument("--pdfs", default="pdfs")
    parser.add_argument("--out", default="_site")
    parser.add_argument("--limit", type=int, help="앞쪽 청크 N개만 (시험용)")
    args = parser.parse_args()
    build(Path(args.index), Path(args.pdfs), Path(args.out), args.limit)


if __name__ == "__main__":
    main()

"""GitHub Issue 질문에 답변 댓글을 만드는 스크립트 (.github/workflows/ask.yml 에서 실행).

동작
    1) Issue 제목([ask] 질문) 또는 댓글(/ask 질문)에서 질문을 읽는다.
    2) pdfrag.py 의 검색과 답변 함수를 그대로 쓴다 (웹 화면, ask 명령과 같은 지시문).
    3) 댓글 본문을 파일로 저장한다. 댓글 작성은 워크플로가 한다.

로컬에서 확인
    python ask_issue.py --question "질문" --out answer.md
"""
from __future__ import annotations

import argparse
import contextlib
import html
import json
import os
import re
import sys
import traceback
from pathlib import Path

import pdfrag

INDEX_DIR = Path(os.environ.get("PDFRAG_INDEX", "index"))
MAX_QUESTION_CHARS = 2000
MAX_ANSWER_CHARS = 40000  # GitHub 댓글 한도는 65,536자
MAX_ERROR_CHARS = 1500
MAX_FIGURES = 10
SHOW_SOURCES = 5          # 본문까지 보여 줄 관련 조항 수 (나머지 근거는 제목만)
MAX_SOURCE_CHARS = 2500   # 조항 하나의 본문 길이 (넘으면 잘라서 원문 쪽 안내)
MAX_COMMENT_CHARS = 60000 # 댓글 전체 길이 (넘으면 뒤쪽 조항부터 본문 생략)

TITLE_RE = re.compile(r"^\s*\[ask\]\s*", re.IGNORECASE)
COMMAND_RE = re.compile(r"^\s*/ask\s+", re.IGNORECASE)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
FIG_PAGE_RE = re.compile(r"_p(\d+)_fig\d+\.\w+$")

USAGE_TEXT = (
    "질문을 찾지 못했습니다.\n\n"
    "- 새 Issue: 제목을 `[ask] 질문` 형식으로 씁니다.\n"
    "- 댓글: `/ask 질문` 형식으로 씁니다."
)


# ---------------------------------------------------------------------------
# 질문 읽기
# ---------------------------------------------------------------------------

def read_question(event_name: str, event: dict) -> str:
    """이벤트에서 질문을 꺼낸다. Issue 는 제목과 본문, 댓글은 /ask 뒤의 내용."""
    if event_name == "issue_comment":
        body = (event.get("comment") or {}).get("body") or ""
        text = COMMAND_RE.sub("", body, count=1) if COMMAND_RE.match(body) else ""
    else:
        issue = event.get("issue") or {}
        title = TITLE_RE.sub("", issue.get("title") or "", count=1).strip()
        body = HTML_COMMENT_RE.sub("", issue.get("body") or "").strip()
        text = "\n\n".join(x for x in (title, body) if x)
    text = HTML_COMMENT_RE.sub("", text).replace("\r\n", "\n").strip()
    return text[:MAX_QUESTION_CHARS]


# ---------------------------------------------------------------------------
# 수식 표기 변환
# ---------------------------------------------------------------------------
# GitHub 는 $...$ 와 $$...$$ 안에서도 마크다운 이스케이프를 먼저 처리해서
# \\ 가 \ 로, \{ 가 { 로, \, 가 , 로 바뀐다 (경우 나눔 식과 중괄호가 깨짐).
# ```math 블록과 $`...`$ 표기는 내용을 그대로 수식 렌더러에 넘긴다.

FENCE_RE = re.compile(r"(^[ \t]*```.*?^[ \t]*```[ \t]*$)", re.MULTILINE | re.DOTALL)
# 한 줄(또는 여러 줄)을 혼자 차지하는 $$...$$. 앞에 목록 기호가 있을 수 있다.
BLOCK_MATH_RE = re.compile(
    r"^([ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?)\$\$((?:(?!\$\$).)+?)\$\$[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
INLINE_MATH_RE = re.compile(
    r"(?P<keep>\$`[^`\n]*`\$|`[^`\n]*`)"
    r"|\$\$(?P<disp>(?:(?!\$\$)[^\n`])+?)\$\$"
    r"|(?<![\\$])\$(?![\s$])(?P<inl>[^$\n`]*?[^\s$`\\])\$(?![$\d])"
)


def _block_math(m: re.Match) -> str:
    prefix, body = m.group(1), m.group(2)
    if "```" in body or "`" in body:
        return m.group(0)
    lines = [line.strip() for line in body.strip().split("\n") if line.strip()]
    if prefix:
        # 목록 안의 ```math 는 수식으로 그려지지 않으므로 한 줄 수식으로 쓴다.
        return prefix + "$`\\displaystyle " + _inline_tex(" ".join(lines)) + "`$"
    return "```math\n" + "\n".join(lines) + "\n```"


def _inline_tex(tex: str) -> str:
    # $`...`$ 안의 < > 는 GitHub 에서 &amp;gt; 처럼 두 번 바뀌어 깨진다.
    return tex.replace("<", "\\lt ").replace(">", "\\gt ")


def _inline_math(m: re.Match) -> str:
    if m.group("keep") is not None:
        return m.group(0)
    if m.group("disp") is not None:
        return "$`\\displaystyle " + _inline_tex(m.group("disp").strip()) + "`$"
    return "$`" + _inline_tex(m.group("inl")) + "`$"


def github_math(text: str) -> str:
    """답변의 $...$, $$...$$ 를 GitHub 에서 깨지지 않는 표기로 바꾼다."""
    parts = FENCE_RE.split(text)
    text = "".join(
        part if i % 2 else BLOCK_MATH_RE.sub(_block_math, part)
        for i, part in enumerate(parts)
    )
    parts = FENCE_RE.split(text)
    return "".join(
        part if i % 2 else INLINE_MATH_RE.sub(_inline_math, part)
        for i, part in enumerate(parts)
    )


# ---------------------------------------------------------------------------
# 댓글 본문
# ---------------------------------------------------------------------------

def scrub(text: str) -> str:
    """댓글에 API 키가 섞여 나가지 않도록 가린다 (로그와 달리 댓글은 자동으로 가려지지 않음)."""
    key = os.environ.get("OPENAI_API_KEY", "")
    if len(key) >= 8:
        text = text.replace(key, "***")
    return text


def quote_question(question: str) -> str:
    flat = " ".join(question.split())
    if len(flat) > 300:
        flat = flat[:300] + " ..."
    return f"> **질문** {flat}"


# --- 관련 조항 본문 -----------------------------------------------------------

TABLE_SPLIT_RE = re.compile(r"(<table>.*?</table>)", re.DOTALL)
DISPLAY_EQ_RE = re.compile(r"\$\$(.+?)\$\$")
TABLE_MENTION_RE = re.compile(r"\b(?:(Sec\.\s*\d+[A-Z]?)\s+)?Table\s+(\d+[A-Z]?)\b")
SEC_TAIL_RE = re.compile(r"Sec\.\s*\d+[A-Z]?$")
# 문장이 끝난 줄 뒤, 또는 목록처럼 시작하는 줄 앞에서 문단을 나눈다.
SENTENCE_END_RE = re.compile(r"[.:;!?)]$")
ITEM_START_RE = re.compile(r"^(?:[-–—•·]\s|\(?[a-z0-9ivx]{1,4}\)\s|Guidance note|Note\b|Table \d|Figure \d)")
MD_ESCAPE_RE = re.compile(r"([\\`*_\[\]|~<>])")
LINE_START_RE = re.compile(r"^(\d+)([.)])(\s)|^([#+\-=>])")


def hesc(text: str) -> str:
    """HTML 이스케이프. $ 도 바꿔서 GitHub 가 수식으로 읽지 않게 한다."""
    return html.escape(text).replace("$", "&#36;")


def escape_md(text: str) -> str:
    """원문 글자가 마크다운 서식(굵게, 링크, 수식)으로 바뀌지 않도록 기호 앞에 \\ 를 붙인다."""
    text = html.unescape(text).replace("&", "&amp;")
    text = MD_ESCAPE_RE.sub(r"\\\1", text)
    # \$ 로는 GitHub 수식 인식을 막지 못하므로 HTML 문자로 바꾼다.
    text = text.replace("$", "&#36;")
    return LINE_START_RE.sub(
        lambda m: f"{m.group(1)}\\{m.group(2)}{m.group(3)}" if m.group(1) else "\\" + m.group(4),
        text,
    )


def plain_line(line: str) -> str:
    """수식을 그릴 수 없는 자리(제목)용. $$...$$ 는 <code> 로 LaTeX 그대로."""
    parts = DISPLAY_EQ_RE.split(line)
    return "".join(
        "<code>" + hesc(p.strip()) + "</code>" if i % 2 else escape_md(p)
        for i, p in enumerate(parts)
    )


def math_block(tex: str) -> str:
    return "```math\n" + tex.strip() + "\n```"


TABLE_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$([^$]+?)\$", re.DOTALL)


def table_html(table: str) -> str:
    """표 HTML. 칸 안의 $...$ 가 있으면 GitHub 가 댓글의 다른 수식까지 그리지 않으므로
    표 안의 수식은 <code> 로 감싸 LaTeX 그대로 보여 준다."""
    return TABLE_MATH_RE.sub(
        lambda m: "<code>" + (m.group(1) or m.group(2)).strip().replace("$", "&#36;") + "</code>",
        table,
    ).replace("$", "&#36;")


def table_tags(chunk: dict, text: str) -> list[str]:
    """본문이 언급한 표 이름 (예: [Pt.3 Ch.12 Sec.4 Table 2]). 이 청크 자신은 뺀다."""
    sec = chunk.get("sec", "")
    own = chunk.get("ref", "")
    plain = TABLE_SPLIT_RE.sub(" ", text)
    tags: list[str] = []
    for m in TABLE_MENTION_RE.finditer(plain):
        base = SEC_TAIL_RE.sub(m.group(1).replace(" ", ""), sec) if m.group(1) and sec else sec
        tag = f"{base} Table {m.group(2)}".strip()
        if tag != own and tag not in tags:
            tags.append(tag)
    return tags


def render_chunk(chunk: dict) -> str:
    """청크 본문을 GitHub 마크다운으로: 문단은 이어 붙이고, 수식은 math 블록, 표는 HTML 그대로.

    GitHub 는 한 <details> 안에 한 줄 수식($`...`$)과 ```math 블록이 섞이면 math 블록을
    수식으로 그리지 않는다. 그래서 문장 중간의 수식도 모두 math 블록으로 꺼내 쓴다."""
    text = chunk["text"]
    pages = chunk["page_start"]
    blocks: list[str] = []
    para: list[str] = []
    used = 0
    cut = False

    def flush() -> None:
        if para:
            blocks.append(" ".join(para))
            para.clear()

    def add_text(piece: str) -> None:
        piece = piece.strip()
        if not piece:
            return
        if para and (SENTENCE_END_RE.search(para[-1]) or ITEM_START_RE.match(piece)):
            flush()
        para.append(escape_md(piece))

    def add_line(line: str) -> None:
        for k, part in enumerate(DISPLAY_EQ_RE.split(line)):
            if k % 2:
                flush()
                # 줄이 수식으로 시작하면 예시처럼 "Equation:" 을 붙인다.
                label = "Equation:\n" if k == 1 and line.startswith("$$") else ""
                blocks.append(label + math_block(part))
            else:
                add_text(part)

    # 첫 줄이 조항 제목(예: "1.2.1 Gross required thickness")이면 굵게 따로 쓴다.
    first, _, rest = text.partition("\n")
    title = chunk.get("title", "")
    if title and first.strip().endswith(title) and len(first) <= len(title) + 20:
        blocks.append(f"**{plain_line(first.strip())}**")
        used += len(first)
        text = rest

    for i, seg in enumerate(TABLE_SPLIT_RE.split(text)):
        if cut:
            break
        if i % 2:  # 표
            flush()
            if used + len(seg) > MAX_SOURCE_CHARS:
                blocks.append(f"\\[표 생략: 원문 p.{pages} 참조\\]")
            else:
                blocks.append(table_html(seg))
            used += min(len(seg), 200)
            continue
        for raw in seg.split("\n"):
            line = raw.strip()
            if not line:
                flush()
                continue
            if used + len(line) > MAX_SOURCE_CHARS:
                room = max(0, MAX_SOURCE_CHARS - used)
                head = line[:room].rsplit(" ", 1)[0] if room > 40 else ""
                if head and "$$" not in head:
                    add_text(head + " …")
                cut = True
                break
            used += len(line)
            add_line(line)
    flush()
    if cut:
        blocks.append(f"*(이하 생략: 원문 p.{pages}에서 계속)*")
    tags = table_tags(chunk, text)
    if tags:
        blocks.append(" ".join(f"\\[{escape_md(t)}\\]" for t in tags))
    return "\n\n".join(blocks)


def source_head(n: int, score: float, chunk: dict) -> str:
    pages = (
        f"p.{chunk['page_start']}"
        if chunk["page_start"] == chunk["page_end"]
        else f"p.{chunk['page_start']}-{chunk['page_end']}"
    )
    name = chunk.get("ref") or chunk.get("title") or chunk.get("id") or "(조항 표기 없음)"
    return f"[{n}] {name} · {chunk['source']} {pages} · 유사도 {score:.3f}"


def source_trail(chunk: dict) -> str:
    """계층 경로: Sec > 장 제목 > ... > 조항 번호와 제목."""
    parts = [chunk.get("sec", "")] + [p.strip() for p in chunk.get("path", "").split(" > ")]
    last = " ".join(x for x in (chunk.get("id", ""), chunk.get("title", "")) if x)
    return " / ".join(x for x in parts + [last] if x)


def source_entry(n: int, score: float, chunk: dict, with_body: bool = True) -> str:
    """접힌 조항 블록 하나. <summary> 뒤와 </details> 앞의 빈 줄이 있어야 안쪽 마크다운이 그려진다."""
    head = hesc(source_head(n, score, chunk))
    if not with_body:
        return f"<details>\n<summary>{head}</summary>\n\n*(댓글 길이 제한으로 본문 생략)*\n\n</details>"
    trail = hesc(source_trail(chunk))
    return (
        f"<details>\n<summary>{head}</summary>\n\n"
        f"<sub>{trail}</sub>\n\n{render_chunk(chunk)}\n\n</details>"
    )


def sources_block(hits: list[tuple[float, dict]], n_body: int | None = None) -> str:
    """관련 조항 상위 SHOW_SOURCES 건은 본문까지 접어서, 나머지는 제목만.
    n_body 는 본문을 넣을 조항 수 (댓글 길이를 맞출 때 줄인다)."""
    shown = hits[:SHOW_SOURCES]
    n_body = len(shown) if n_body is None else n_body
    out = [f"**관련 조항 ({len(shown)})**"]
    out += [
        source_entry(n, score, chunk, with_body=n <= n_body)
        for n, (score, chunk) in enumerate(shown, start=1)
    ]
    rest = hits[SHOW_SOURCES:]
    if rest:
        items = "\n".join(
            f"<li>{hesc(source_head(n, score, chunk))}</li>"
            for n, (score, chunk) in enumerate(rest, start=SHOW_SOURCES + 1)
        )
        out.append(
            f"<details>\n<summary>답변에 쓴 그 밖의 근거 {len(rest)}건 (제목만)</summary>\n"
            f"<ul>\n{items}\n</ul>\n</details>"
        )
    return "\n\n".join(out)


def figures_block(hits: list[tuple[float, dict]]) -> str:
    figs = pdfrag.hit_figures(hits)
    if not figs:
        return ""
    items = []
    for fig in figs[:MAX_FIGURES]:
        name = fig.get("caption") or fig["file"]
        page = FIG_PAGE_RE.search(fig["file"])
        where = f" (p.{page.group(1)})" if page else ""
        items.append(f"<li>{hesc(name)}{where}</li>")
    if len(figs) > MAX_FIGURES:
        items.append(f"<li>그 밖에 {len(figs) - MAX_FIGURES}건</li>")
    return (
        f"<details>\n<summary>관련 그림 {len(figs)}건 (이름만 표시, 이미지는 원문이나 웹 화면에서 확인)</summary>\n"
        "<ul>\n" + "\n".join(items) + "\n</ul>\n</details>"
    )


def answer_comment(question: str, reply: str, hits: list[tuple[float, dict]],
                   usage: pdfrag.Usage) -> str:
    reply = reply.strip() or "답변이 비어 있습니다. 질문을 바꿔 다시 시도해 주세요."
    if len(reply) > MAX_ANSWER_CHARS:
        reply = reply[:MAX_ANSWER_CHARS] + "\n\n(답변이 길어 여기서 잘랐습니다.)"
    head = [quote_question(question), github_math(reply)]
    tail = [
        figures_block(hits),
        "---",
        f"<sub>{usage.report()} · 답변 모델 {html.escape(pdfrag.ANSWER_MODEL)}<br>"
        "자동 생성된 답변입니다. 수치, 수식, 조항 번호는 원문과 대조하세요.</sub>",
    ]
    # 댓글 한도(65,536자)를 넘지 않도록 뒤쪽 조항부터 본문을 뺀다.
    n_body = min(SHOW_SOURCES, len(hits))
    while True:
        body = "\n\n".join(b for b in head + [sources_block(hits, n_body)] + tail if b)
        if len(body) <= MAX_COMMENT_CHARS or n_body == 0:
            break
        n_body -= 1
    return scrub(body) + "\n"


def error_comment(question: str, message: str) -> str:
    message = scrub(message.strip())[:MAX_ERROR_CHARS]
    if os.environ.get("GITHUB_ACTIONS") and "OPENAI_API_KEY를 찾지 못했습니다" in message:
        message = (
            "OPENAI_API_KEY를 찾지 못했습니다.\n"
            "저장소 Settings > Secrets and variables > Actions 에 OPENAI_API_KEY 를 등록하세요 "
            "(Codespaces secret 이 아니라 Actions secret)."
        )
    blocks = [
        quote_question(question) if question else "",
        "답변을 만들지 못했습니다.",
        f"<pre>{html.escape(message)}</pre>",
    ]
    run_url = os.environ.get("RUN_URL")
    if run_url:
        blocks.append(f"[실행 기록]({run_url})")
    return "\n\n".join(b for b in blocks if b) + "\n"


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------

def make_answer(question: str) -> str:
    client = pdfrag.make_client()
    usage = pdfrag.Usage()
    vectors, chunks = pdfrag.load_index(INDEX_DIR)
    hits = pdfrag.search(client, vectors, chunks, question, pdfrag.TOP_K, usage)
    # pdfrag.answer 는 답변을 표준 출력으로 흘려보낸다. 실행 로그(stderr)로 돌린다.
    with contextlib.redirect_stdout(sys.stderr):
        reply = pdfrag.answer(client, question, hits, [], usage)
    return answer_comment(question, reply, hits, usage)


def main() -> int:
    parser = argparse.ArgumentParser(description="Issue 질문에 답변 댓글 본문 작성")
    parser.add_argument("--question", help="이벤트 파일 대신 쓸 질문 (로컬 확인용)")
    parser.add_argument("--out", default=os.environ.get("ANSWER_FILE", "answer.md"))
    args = parser.parse_args()

    question = ""
    code = 0
    try:
        if args.question is not None:
            question = args.question.strip()[:MAX_QUESTION_CHARS]
        else:
            with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
                event = json.load(f)
            question = read_question(os.environ.get("GITHUB_EVENT_NAME", ""), event)
        body = make_answer(question) if question else USAGE_TEXT + "\n"
    except SystemExit as e:
        # pdfrag 의 make_client, load_index 는 sys.exit(안내문) 으로 끝낸다.
        body = error_comment(question, str(e.code) if e.code else "원인을 알 수 없이 중단되었습니다.")
        code = 1
    except Exception as e:
        traceback.print_exc()
        body = error_comment(question, f"{type(e).__name__}: {e}")
        code = 1

    Path(args.out).write_text(body, encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())

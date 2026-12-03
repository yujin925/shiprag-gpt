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
        return prefix + "$`\\displaystyle " + " ".join(lines) + "`$"
    return "```math\n" + "\n".join(lines) + "\n```"


def _inline_math(m: re.Match) -> str:
    if m.group("keep") is not None:
        return m.group(0)
    if m.group("disp") is not None:
        return "$`\\displaystyle " + m.group("disp").strip() + "`$"
    return "$`" + m.group("inl") + "`$"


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


def sources_block(hits: list[tuple[float, dict]]) -> str:
    items = "\n".join(
        f"<li>[{n}] {html.escape(pdfrag.label(chunk))} (유사도 {score:.3f})</li>"
        for n, (score, chunk) in enumerate(hits, start=1)
    )
    return (
        f"<details>\n<summary>근거 {len(hits)}건</summary>\n"
        f"<ul>\n{items}\n</ul>\n</details>"
    )


def figures_block(hits: list[tuple[float, dict]]) -> str:
    figs = pdfrag.hit_figures(hits)
    if not figs:
        return ""
    items = []
    for fig in figs[:MAX_FIGURES]:
        name = fig.get("caption") or fig["file"]
        page = FIG_PAGE_RE.search(fig["file"])
        where = f" (p.{page.group(1)})" if page else ""
        items.append(f"<li>{html.escape(name)}{where}</li>")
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
    blocks = [
        quote_question(question),
        github_math(reply),
        sources_block(hits),
        figures_block(hits),
        "---",
        f"<sub>{usage.report()} · 답변 모델 {html.escape(pdfrag.ANSWER_MODEL)}<br>"
        "자동 생성된 답변입니다. 수치, 수식, 조항 번호는 원문과 대조하세요.</sub>",
    ]
    return scrub("\n\n".join(b for b in blocks if b)) + "\n"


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

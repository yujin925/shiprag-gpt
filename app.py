"""pdfrag 웹 화면 (Streamlit).

실행
    streamlit run app.py

다른 PC에서 접속하게 하려면
    streamlit run app.py --server.address 0.0.0.0 --server.port 8501
    접속 주소: http://<이 PC의 IP>:8501

pdfrag.py 와 같은 폴더에 두고, 먼저 `python pdfrag.py build ...` 로 index/ 를 만들어 둔다.
다른 인덱스 폴더를 쓰려면 환경 변수 PDFRAG_INDEX 로 지정한다.
로그인 기능이 없으므로 사내망에서만 사용한다.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import streamlit as st

import pdfrag

INDEX_DIR = Path(os.environ.get("PDFRAG_INDEX", "index"))
TABLE_BLOCK_RE = re.compile(r"(<table>.*?</table>)", re.DOTALL)
EQ_LINE_RE = re.compile(r"^\$\$(.+?)\$\$\s*(.*)$")
MAX_FIGURES = 6

st.set_page_config(page_title="PDF 문답", layout="wide")


@st.cache_resource(show_spinner="인덱스를 불러오는 중")
def get_index(path_str: str, mtime: float):
    """인덱스 로드. meta.json 수정 시각이 바뀌면 다시 읽는다."""
    path = Path(path_str)
    vectors, chunks = pdfrag.load_index(path)
    meta = pdfrag.load_json(path / "meta.json")
    return vectors, chunks, meta


@st.cache_resource
def get_client():
    return pdfrag.make_client()


def stream_answer(client, question: str, hits, history: list[dict], usage: pdfrag.Usage):
    """답변 텍스트 조각을 차례로 내보내는 제너레이터."""
    user = f"근거:\n{pdfrag.build_context(hits)}\n\n질문: {question}"
    messages = [{"role": "system", "content": pdfrag.ANSWER_SYSTEM}] + history + [
        {"role": "user", "content": user}
    ]
    kwargs = {}
    if pdfrag.ANSWER_REASONING:
        kwargs["reasoning_effort"] = pdfrag.ANSWER_REASONING
    stream = client.chat.completions.create(
        model=pdfrag.ANSWER_MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        **kwargs,
    )
    for event in stream:
        if getattr(event, "usage", None):
            usage.add_chat(event.usage)
        if not event.choices:
            continue
        delta = event.choices[0].delta.content
        if delta:
            yield delta


def pack_hits(hits) -> list[dict]:
    """세션에 저장할 수 있는 형태로 변환."""
    return [
        {
            "label": pdfrag.label(chunk),
            "path": chunk.get("path", ""),
            "score": score,
            "text": chunk["text"],
            "equations": chunk.get("equations", []),
            "figures": chunk.get("figures", []),
        }
        for score, chunk in hits
    ]


def collect_figures(sources: list[dict]) -> list[dict]:
    """근거에 연결된 그림 목록 (중복 제거, 순서 유지, 파일이 있는 것만)."""
    out: list[dict] = []
    seen: set = set()
    for src in sources:
        for fig in src.get("figures", []):
            path = INDEX_DIR / "figures" / fig["file"]
            if fig["file"] in seen or not path.is_file():
                continue
            seen.add(fig["file"])
            out.append({"path": str(path), "caption": fig.get("caption", "")})
    return out


def render_figures(sources: list[dict]) -> None:
    """답변 아래에 관련 그림을 표시."""
    figs = collect_figures(sources)
    if not figs:
        return
    with st.expander(f"관련 그림 {len(figs)}건", expanded=True):
        for fig in figs[:MAX_FIGURES]:
            st.image(fig["path"], caption=fig["caption"])
        if len(figs) > MAX_FIGURES:
            st.caption(f"그림 {len(figs) - MAX_FIGURES}건은 근거 목록에서 확인할 수 있습니다.")


def render_text(text: str) -> None:
    """청크 본문 표시. 표는 HTML 로, $$...$$ 로 시작하는 줄은 수식으로 그린다."""
    for seg in TABLE_BLOCK_RE.split(text):
        if not seg.strip():
            continue
        if seg.startswith("<table>"):
            st.markdown(seg, unsafe_allow_html=True)
            continue
        buf: list[str] = []

        def flush() -> None:
            if any(line.strip() for line in buf):
                st.text("\n".join(buf))
            buf.clear()

        for line in seg.split("\n"):
            m = EQ_LINE_RE.match(line.strip())
            if m:
                flush()
                st.latex(m.group(1))
                if m.group(2):
                    st.caption(m.group(2))
            else:
                buf.append(line)
        flush()


def render_sources(sources: list[dict], expanded: bool = False) -> None:
    if not sources:
        return
    with st.expander(f"근거 {len(sources)}건", expanded=expanded):
        for n, src in enumerate(sources, start=1):
            st.markdown(f"**[{n}] {src['label']}** (유사도 {src['score']:.3f})")
            if src.get("path"):
                st.caption(src["path"])
            render_text(src["text"])
            images = [INDEX_DIR / "equations" / name for name in src.get("equations", [])]
            images = [p for p in images if p.is_file()]
            if images:
                st.caption("원문 수식 이미지 (LaTeX 변환 결과 대조용)")
                for p in images:
                    st.image(str(p))
            for fig in collect_figures([src]):
                st.image(fig["path"], caption=fig["caption"])
            st.divider()


def model_history(messages: list[dict]) -> list[dict]:
    """GPT에 다시 보낼 이전 대화. 검색 전용 결과는 제외하고 최근 몇 턴만."""
    pairs: list[dict] = []
    pending_user: dict | None = None
    for msg in messages:
        if msg["role"] == "user":
            pending_user = msg
        elif msg["role"] == "assistant" and msg.get("kind") == "answer" and pending_user:
            pairs.append({"role": "user", "content": pending_user["content"]})
            pairs.append({"role": "assistant", "content": msg["content"]})
            pending_user = None
    return pairs[-pdfrag.HISTORY_TURNS * 2:]


# ---------------------------------------------------------------------------
# 준비
# ---------------------------------------------------------------------------

if not os.environ.get("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일 또는 환경 변수로 설정하세요.")
    st.stop()

meta_path = INDEX_DIR / "meta.json"
try:
    vectors, chunks, meta = get_index(
        str(INDEX_DIR), meta_path.stat().st_mtime if meta_path.exists() else 0.0
    )
except SystemExit as e:
    st.error(str(e))
    st.stop()

client = get_client()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "usage" not in st.session_state:
    st.session_state.usage = pdfrag.Usage()
usage: pdfrag.Usage = st.session_state.usage


# ---------------------------------------------------------------------------
# 사이드바
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("설정")
    top_k = st.slider("사용할 근거 수", min_value=1, max_value=20, value=pdfrag.TOP_K)
    search_only = st.toggle("검색만 하기 (GPT 답변 없음)", value=False)
    if st.button("대화 지우기", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("인덱스")
    st.caption(f"청크 {len(chunks):,}개")
    st.caption(f"임베딩 모델: {meta.get('embedding_model', '')}")
    st.caption(f"답변 모델: {pdfrag.ANSWER_MODEL}")
    st.caption(f"빌드 시각: {meta.get('built_at', '')}")
    with st.expander("문서 목록"):
        for name in meta.get("files", []):
            st.caption(name)

    st.divider()
    st.subheader("이 세션의 토큰 사용량")
    usage_box = st.empty()


def show_usage() -> None:
    usage_box.caption(
        f"GPT 입력 {usage.chat_in:,}\n\nGPT 출력 {usage.chat_out:,}\n\n임베딩 {usage.embed_in:,}"
    )


show_usage()


# ---------------------------------------------------------------------------
# 대화 화면
# ---------------------------------------------------------------------------

st.title("PDF 문답")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_figures(msg.get("sources", []))
            render_sources(msg.get("sources", []), expanded=msg.get("kind") == "search")

question = st.chat_input("질문을 입력하세요")

if question:
    question = question.strip()

if question:
    history = model_history(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("관련 조항을 찾는 중"):
                hits = pdfrag.search(client, vectors, chunks, question, top_k, usage)
            sources = pack_hits(hits)
            if search_only:
                reply = f"검색 결과 {len(sources)}건"
                kind = "search"
                st.markdown(reply)
            else:
                reply = st.write_stream(stream_answer(client, question, hits, history, usage))
                if not isinstance(reply, str):
                    reply = "".join(str(x) for x in reply)
                kind = "answer"
            render_figures(sources)
            render_sources(sources, expanded=search_only)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "kind": kind, "sources": sources}
            )
        except Exception as e:
            st.error(f"요청 처리 중 오류가 발생했습니다: {e}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"오류: {e}", "kind": "error", "sources": []}
            )

    show_usage()
// pdfrag 웹 화면 (GitHub Pages). app.py (Streamlit) 와 같은 동작을 브라우저에서 한다.
//   1) data/ 의 청크와 int8 벡터를 내려받는다 (처음 한 번).
//   2) 질문을 OpenAI 로 임베딩하고, 브라우저에서 내적으로 상위 k개 청크를 고른다.
//   3) 청크와 질문을 GPT 에 보내 답변을 스트리밍으로 받는다.
// API 키는 사용자가 입력하고, 이 브라우저에서 api.openai.com 으로만 보낸다.
"use strict";

const API = "https://api.openai.com/v1";
const KEY_STORE = "pdfrag_openai_key";
const MAX_FIGURES = 6;

const state = {
  config: null,
  chunks: [],
  vectors: null,
  dims: 0,
  ready: false,
  busy: false,
  key: "",
  messages: [],
  usage: { chat_in: 0, chat_out: 0, embed_in: 0 },
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function el(tag, cls, html) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (html !== undefined) node.innerHTML = html;
  return node;
}

// ---------------------------------------------------------------------------
// 수식과 마크다운
// ---------------------------------------------------------------------------

const CODE_SPLIT_RE = /(```[\s\S]*?```|`[^`\n]*`)/;
const MATH_RE = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|(?<![\\$])\$(?![\s$])([^$\n]*?[^\s$\\])\$(?![$\d])/g;
const PLACEHOLDER_RE = /MATHPH(\d+)X/g;

function katexHtml(tex, display) {
  try {
    return katex.renderToString(tex.trim(), { displayMode: display, throwOnError: false });
  } catch (e) {
    return `<code>${esc(tex)}</code>`;
  }
}

// 수식을 자리표시자로 바꿔 두고, 마크다운 변환과 소독이 끝난 뒤 KaTeX 결과로 채운다.
function protectMath(text, store) {
  return text.split(CODE_SPLIT_RE).map((part, i) => (i % 2 ? part : part.replace(
    MATH_RE,
    (m, d1, d2, i1, i2) => {
      store.push({ tex: d1 ?? d2 ?? i1 ?? i2, display: d1 !== undefined || d2 !== undefined });
      return `MATHPH${store.length - 1}X`;
    },
  ))).join("");
}

function fillMath(html, store) {
  return html.replace(PLACEHOLDER_RE, (m, n) => {
    const item = store[Number(n)];
    return item ? katexHtml(item.tex, item.display) : m;
  });
}

function renderMarkdown(text) {
  const store = [];
  const html = DOMPurify.sanitize(marked.parse(protectMath(text, store), { gfm: true, breaks: true }));
  return fillMath(html, store);
}

// 청크 본문: 표는 HTML, $$...$$ 만 있는 줄은 수식 블록, 나머지는 줄바꿈 그대로.
function renderChunkText(text) {
  let out = "";
  text.split(/(<table>[\s\S]*?<\/table>)/).forEach((seg, i) => {
    if (i % 2) {
      const store = [];
      const t = seg.replace(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g, (m, a, b) => {
        store.push({ tex: a ?? b, display: false });
        return `MATHPH${store.length - 1}X`;
      });
      out += fillMath(DOMPurify.sanitize(t), store);
      return;
    }
    let buf = [];
    const flush = () => {
      if (buf.some((l) => l.trim())) out += `<div class="lines">${buf.join("\n")}</div>`;
      buf = [];
    };
    for (const line of seg.split("\n")) {
      const pieces = line.split(/\$\$(.+?)\$\$/);
      if (pieces.length === 3 && !pieces[0].trim()) {
        flush();
        out += `<div class="eq">${katexHtml(pieces[1], true)}</div>`;
        if (pieces[2].trim()) buf.push(esc(pieces[2].trim()));
        continue;
      }
      buf.push(pieces.map((p, k) => (k % 2 ? katexHtml(p, false) : esc(p))).join(""));
    }
    flush();
  });
  return out;
}

// ---------------------------------------------------------------------------
// 인덱스, 검색, 근거 (pdfrag.py 와 같은 형식)
// ---------------------------------------------------------------------------

function label(c) {
  const pages = c.page_start === c.page_end ? `p.${c.page_start}` : `p.${c.page_start}-${c.page_end}`;
  const head = [c.ref || c.id || "", c.title || ""].filter(Boolean).join(" ");
  const parts = [c.source, pages];
  if (head) parts.push(head);
  return parts.join(" | ");
}

function buildContext(hits) {
  return hits.map((h, n) => {
    const c = state.chunks[h.i];
    let head = `[${n + 1}] ${label(c)}`;
    if (c.path) head += `\n위치: ${c.path}`;
    if (c.figures && c.figures.length) head += "\n관련 그림: " + c.figures.map((f) => f.caption).join("; ");
    return `${head}\n${c.text}`;
  }).join("\n\n");
}

function search(qv, k) {
  const n = state.chunks.length;
  const d = state.dims;
  const v = state.vectors;
  const scale = state.config.scale;
  const scores = new Float32Array(n);
  for (let i = 0, off = 0; i < n; i++, off += d) {
    let s = 0;
    for (let j = 0; j < d; j++) s += v[off + j] * qv[j];
    scores[i] = s * scale;
  }
  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((a, b) => scores[b] - scores[a]);
  return order.slice(0, Math.min(k, n)).map((i) => ({ i, score: scores[i] }));
}

// ---------------------------------------------------------------------------
// OpenAI
// ---------------------------------------------------------------------------

async function openai(path, body) {
  const r = await fetch(API + path, {
    method: "POST",
    headers: { Authorization: `Bearer ${state.key}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try {
      const j = await r.json();
      msg += ": " + ((j.error && j.error.message) || JSON.stringify(j));
    } catch (e) { /* 본문 없음 */ }
    throw new Error(msg);
  }
  return r;
}

async function embed(question) {
  const r = await openai("/embeddings", { model: state.config.embedding_model, input: [question] });
  const j = await r.json();
  state.usage.embed_in += (j.usage && j.usage.total_tokens) || 0;
  const vec = Float32Array.from(j.data[0].embedding);
  if (vec.length !== state.dims) {
    throw new Error(`임베딩 차원 불일치: 인덱스 ${state.dims}, 응답 ${vec.length}`);
  }
  return vec;
}

async function streamAnswer(question, hits, history, onText) {
  const cfg = state.config;
  const body = {
    model: cfg.answer_model,
    messages: [
      { role: "system", content: cfg.answer_system },
      ...history,
      { role: "user", content: `근거:\n${buildContext(hits)}\n\n질문: ${question}` },
    ],
    stream: true,
    stream_options: { include_usage: true },
  };
  if (cfg.answer_reasoning) body.reasoning_effort = cfg.answer_reasoning;
  const r = await openai("/chat/completions", body);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  let text = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") continue;
      let ev;
      try { ev = JSON.parse(data); } catch (e) { continue; }
      if (ev.error) throw new Error(ev.error.message || "스트리밍 오류");
      if (ev.usage) {
        state.usage.chat_in += ev.usage.prompt_tokens || 0;
        state.usage.chat_out += ev.usage.completion_tokens || 0;
      }
      const delta = ev.choices && ev.choices[0] && ev.choices[0].delta && ev.choices[0].delta.content;
      if (delta) {
        text += delta;
        onText(text);
      }
    }
  }
  return text;
}

// GPT 에 다시 보낼 이전 대화. 검색 전용 결과와 오류는 빼고 최근 몇 턴만.
function modelHistory() {
  const pairs = [];
  let pending = null;
  for (const m of state.messages) {
    if (m.role === "user") pending = m;
    else if (m.kind === "answer" && pending) {
      pairs.push({ role: "user", content: pending.content }, { role: "assistant", content: m.content });
      pending = null;
    }
  }
  return pairs.slice(-state.config.history_turns * 2);
}

// ---------------------------------------------------------------------------
// 화면
// ---------------------------------------------------------------------------

function fileUrl(dir, name) {
  return `${dir}/${encodeURIComponent(name)}`;
}

function hideBroken(img) {
  img.addEventListener("error", () => { img.style.display = "none"; });
  return img;
}

function collectFigures(hits) {
  const out = [];
  const seen = new Set();
  for (const h of hits) {
    for (const f of state.chunks[h.i].figures || []) {
      if (!seen.has(f.file)) {
        seen.add(f.file);
        out.push(f);
      }
    }
  }
  return out;
}

function figureNode(f) {
  const fig = el("figure");
  const img = hideBroken(el("img"));
  img.loading = "lazy";
  img.src = fileUrl("figures", f.file);
  img.alt = f.caption || f.file;
  fig.append(img, el("figcaption", "", esc(f.caption || "")));
  return fig;
}

function renderFigures(hits) {
  const figs = collectFigures(hits);
  if (!figs.length) return null;
  const box = el("details", "box");
  box.open = true;
  box.append(el("summary", "", `관련 그림 ${figs.length}건`));
  figs.slice(0, MAX_FIGURES).forEach((f) => box.append(figureNode(f)));
  if (figs.length > MAX_FIGURES) {
    box.append(el("p", "muted", `그림 ${figs.length - MAX_FIGURES}건은 근거 목록에서 확인할 수 있습니다.`));
  }
  return box;
}

function sourceNode(h, n) {
  const c = state.chunks[h.i];
  const s = el("div", "source");
  s.append(el("div", "source-head",
    `[${n}] ${esc(label(c))} <span class="muted">(유사도 ${h.score.toFixed(3)})</span>`));
  if (c.path) s.append(el("div", "source-path", esc(c.path)));
  const pdf = `${fileUrl("pdfs", c.source)}#page=${c.page_start}`;
  s.append(el("div", "source-links",
    `<a href="${esc(pdf)}" target="_blank" rel="noopener">원문 PDF p.${c.page_start} 열기</a>`));

  if (c.clips && c.clips.length) {
    s.append(el("div", "clip-label", "원문 (PDF에서 잘라 낸 이미지)"));
    for (const name of c.clips) {
      const img = hideBroken(el("img", "clip"));
      img.loading = "lazy";
      img.src = fileUrl("clips", name);
      img.alt = `${c.ref || c.title || ""} 원문`;
      s.append(img);
    }
  }
  for (const f of c.figures || []) s.append(figureNode(f));

  const text = el("details");
  text.append(el("summary", "muted", "추출 텍스트 (표·수식 변환 결과)"));
  text.append(el("div", "chunk-text", renderChunkText(c.text)));
  text.open = !(c.clips && c.clips.length);
  s.append(text);
  return s;
}

function renderSources(hits, expanded) {
  const box = el("details", "box");
  box.open = expanded;
  box.append(el("summary", "", `근거 ${hits.length}건`));
  hits.forEach((h, n) => box.append(sourceNode(h, n + 1)));
  return box;
}

function addMessage(cls, html) {
  const node = el("div", `msg ${cls}`, html);
  $("messages").append(node);
  node.scrollIntoView({ block: "end", behavior: "smooth" });
  return node;
}

function showUsage() {
  const u = state.usage;
  $("usage").innerHTML =
    `GPT 입력 ${u.chat_in.toLocaleString()}<br>GPT 출력 ${u.chat_out.toLocaleString()}` +
    `<br>임베딩 ${u.embed_in.toLocaleString()}`;
}

function updateInputs() {
  const enabled = state.ready && !state.busy && !!state.key;
  $("question").disabled = !enabled;
  $("send").disabled = !enabled;
  $("question").placeholder = !state.key
    ? "먼저 왼쪽에서 OpenAI API 키를 입력하세요"
    : "질문을 입력하세요 (Enter 보내기, Shift+Enter 줄바꿈)";
}

// ---------------------------------------------------------------------------
// 질문 처리
// ---------------------------------------------------------------------------

async function ask(question) {
  state.busy = true;
  updateInputs();
  const history = modelHistory();
  state.messages.push({ role: "user", content: question });
  addMessage("user", esc(question));

  const node = addMessage("assistant", '<p class="spinner">관련 조항을 찾는 중</p>');
  const k = Number($("topk").value);
  const searchOnly = $("search-only").checked;
  try {
    const hits = search(await embed(question), k);
    let content;
    let kind;
    if (searchOnly) {
      content = `검색 결과 ${hits.length}건`;
      kind = "search";
      node.innerHTML = `<div class="answer"><p>${esc(content)}</p></div>`;
    } else {
      node.innerHTML = '<div class="answer"><p class="spinner">답변을 만드는 중</p></div>';
      const answerEl = node.querySelector(".answer");
      let pending = null;
      content = await streamAnswer(question, hits, history, (text) => {
        pending = text;
        requestAnimationFrame(() => {
          if (pending !== null) {
            answerEl.innerHTML = renderMarkdown(pending);
            pending = null;
          }
        });
      });
      pending = null;
      answerEl.innerHTML = renderMarkdown(content || "(빈 답변)");
      kind = "answer";
    }
    const figs = renderFigures(hits);
    if (figs) node.append(figs);
    node.append(renderSources(hits, searchOnly));
    state.messages.push({ role: "assistant", content, kind, hits });
  } catch (e) {
    node.classList.add("error");
    node.textContent = `요청 처리 중 오류가 발생했습니다: ${e.message}`;
    state.messages.push({ role: "assistant", content: `오류: ${e.message}`, kind: "error", hits: [] });
  } finally {
    state.busy = false;
    showUsage();
    updateInputs();
    $("question").focus();
  }
}

// ---------------------------------------------------------------------------
// API 키
// ---------------------------------------------------------------------------

function showKeyState() {
  const k = state.key;
  $("key-state").textContent = k ? `키 설정됨 (${k.slice(0, 3)}...${k.slice(-4)})` : "키가 없습니다.";
}

function storeKey() {
  localStorage.removeItem(KEY_STORE);
  sessionStorage.removeItem(KEY_STORE);
  if (!state.key) return;
  ($("key-remember").checked ? localStorage : sessionStorage).setItem(KEY_STORE, state.key);
}

function initKey() {
  const saved = localStorage.getItem(KEY_STORE);
  state.key = saved || sessionStorage.getItem(KEY_STORE) || "";
  $("key-remember").checked = !!saved;
  $("key-apply").addEventListener("click", () => {
    const v = $("key-input").value.trim();
    if (!v) return;
    state.key = v;
    $("key-input").value = "";
    storeKey();
    showKeyState();
    updateInputs();
  });
  $("key-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") $("key-apply").click();
  });
  $("key-remember").addEventListener("change", storeKey);
  $("key-clear").addEventListener("click", () => {
    state.key = "";
    storeKey();
    showKeyState();
    updateInputs();
  });
  showKeyState();
}

// ---------------------------------------------------------------------------
// 시작
// ---------------------------------------------------------------------------

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

// 크기를 아는 이진 파일을 진행률을 보이며 받는다 (압축 전송이어도 풀린 크기로 계산).
async function fetchBytes(url, expected, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(Math.min(got / expected, 1));
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

function showIndexInfo() {
  const cfg = state.config;
  $("index-info").innerHTML = [
    `청크 ${state.chunks.length.toLocaleString()}개`,
    `임베딩 모델: ${esc(cfg.embedding_model)}`,
    `답변 모델: ${esc(cfg.answer_model)}`,
    `빌드 시각: ${esc(cfg.built_at)}`,
  ].join("<br>");
  $("file-list").innerHTML = cfg.files.map((f) => `<li>${esc(f)}</li>`).join("");
}

async function init() {
  initKey();
  showUsage();
  updateInputs();

  $("topk").addEventListener("input", () => { $("topk-value").textContent = $("topk").value; });
  $("clear-chat").addEventListener("click", () => {
    state.messages = [];
    $("messages").innerHTML = "";
  });
  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("question").value.trim();
    if (!q || state.busy || !state.ready || !state.key) return;
    $("question").value = "";
    ask(q);
  });
  $("question").addEventListener("keydown", (e) => {
    // 한글 입력 중(조합 중) Enter 는 보내지 않는다.
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("ask-form").requestSubmit();
    }
  });

  try {
    if (!window.marked || !window.katex || !window.DOMPurify) {
      throw new Error("화면 라이브러리(marked, KaTeX, DOMPurify)를 불러오지 못했습니다. 네트워크를 확인하세요.");
    }
    state.config = await fetchJson("data/config.json");
    const cfg = state.config;
    $("topk").value = cfg.top_k;
    $("topk-value").textContent = cfg.top_k;
    const expected = cfg.chunks * cfg.dims;
    const [chunks, bytes] = await Promise.all([
      fetchJson("data/chunks.json"),
      fetchBytes("data/vectors.i8", expected, (p) => {
        $("loading-bar").value = p;
        $("loading-text").textContent = `인덱스를 불러오는 중 (${Math.round(p * 100)}%)`;
      }),
    ]);
    if (bytes.length !== expected || chunks.length !== cfg.chunks) {
      throw new Error("인덱스 파일 크기가 맞지 않습니다. 사이트를 다시 배포하세요.");
    }
    state.chunks = chunks;
    state.vectors = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    state.dims = cfg.dims;
    state.ready = true;
    $("loading").hidden = true;
    showIndexInfo();
  } catch (e) {
    $("loading-text").textContent = `불러오기 실패: ${e.message}`;
    $("loading-bar").hidden = true;
    $("index-info").textContent = "인덱스를 불러오지 못했습니다.";
  }
  updateInputs();
}

document.addEventListener("DOMContentLoaded", init);

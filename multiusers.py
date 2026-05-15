"""멀티유저 Supabase RAG Streamlit 앱 (user 테이블 로그인, sessions/chat_messages에 user_id).

DB 준비: `7.MultiService/prompts/multi-session-ref.sql` 실행 후,
같은 폴더의 `multiusers-schema.sql` 을 Supabase SQL Editor에서 실행하세요.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
LOG_DIR = REPO_ROOT / "logs"

load_dotenv(dotenv_path=ENV_PATH)

# ---------------------------------------------------------------------------
# Logging (WARNING/ERROR only)
# ---------------------------------------------------------------------------


def _setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
    log_path = LOG_DIR / log_name

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.WARNING)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(ch)

    for name in (
        "httpx",
        "httpcore",
        "urllib3",
        "openai",
        "langchain",
        "langchain_openai",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers")


logger = _setup_logging()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _read_streamlit_secrets(keys: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        sec = st.secrets
        for k in keys:
            if k in sec:
                v = str(sec[k]).strip()
                if v:
                    out[k] = v
    except Exception:
        pass
    return out


def get_app_config() -> dict[str, str]:
    """1) st.secrets 우선, 2) .env / os.environ."""
    keys = ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY")
    merged = _read_streamlit_secrets(keys)
    load_dotenv(dotenv_path=ENV_PATH)
    for k in keys:
        if k not in merged:
            v = os.getenv(k, "").strip()
            if v:
                merged[k] = v
    return merged


def env_ok(cfg: dict[str, str]) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for k in ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY"):
        if not cfg.get(k, "").strip():
            missing.append(k)
    return (len(missing) == 0, missing)


def get_supabase(cfg: dict[str, str]) -> Client | None:
    ok, _ = env_ok(cfg)
    if not ok:
        return None
    url = cfg["SUPABASE_URL"].strip()
    key = cfg["SUPABASE_ANON_KEY"].strip()
    try:
        return create_client(url, key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Supabase client failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Password (bcrypt, 평문 저장 금지)
# ---------------------------------------------------------------------------


def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(plain: str, stored_hash: str) -> bool:
    try:
        return bcrypt.checkpw(
            plain.encode("utf-8"),
            stored_hash.encode("ascii"),
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Auth (public.user 테이블)
# ---------------------------------------------------------------------------


def register_user(client: Client, login_id: str, password: str) -> tuple[bool, str]:
    lid = login_id.strip()
    if not lid or not password:
        return False, "로그인 ID와 비밀번호를 입력해 주세요."
    if len(password) < 4:
        return False, "비밀번호는 4자 이상으로 설정해 주세요."
    ph = hash_password(password)
    try:
        client.table("user").insert(
            {"login_id": lid, "password_hash": ph}
        ).execute()
    except Exception as exc:  # noqa: BLE001
        logger.warning("register_user: %s", exc)
        err = str(exc).lower()
        if "duplicate" in err or "unique" in err:
            return False, "이미 사용 중인 로그인 ID입니다."
        return False, f"회원가입에 실패했습니다: {exc}"
    return True, "회원가입이 완료되었습니다. 로그인해 주세요."


def login_user(client: Client, login_id: str, password: str) -> tuple[str | None, str]:
    lid = login_id.strip()
    if not lid or not password:
        return None, "로그인 ID와 비밀번호를 입력해 주세요."
    try:
        res = (
            client.table("user")
            .select("id,password_hash")
            .eq("login_id", lid)
            .limit(1)
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("login_user: %s", exc)
        return None, f"로그인 조회 실패: {exc}"
    rows = res.data or []
    if not rows:
        return None, "로그인 ID 또는 비밀번호가 올바르지 않습니다."
    row = rows[0]
    if not verify_password(password, row["password_hash"]):
        return None, "로그인 ID 또는 비밀번호가 올바르지 않습니다."
    return str(row["id"]), ""


# ---------------------------------------------------------------------------
# Sessions / messages / vectors (항상 user_id 필터)
# ---------------------------------------------------------------------------


def session_belongs_to_user(
    client: Client, user_id: str, session_id: str
) -> bool:
    res = (
        client.table("sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return bool(res.data)


def fetch_sessions(client: Client, user_id: str) -> list[dict[str, Any]]:
    res = (
        client.table("sessions")
        .select("id,title,updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return list(res.data or [])


def ensure_session_row(
    client: Client, session_id: str, user_id: str, title: str = "새 세션"
) -> None:
    chk = (
        client.table("sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if chk.data:
        return
    client.table("sessions").insert(
        {"id": session_id, "title": title, "user_id": user_id}
    ).execute()


def update_session_title(
    client: Client, user_id: str, session_id: str, title: str
) -> None:
    client.table("sessions").update(
        {"title": title, "updated_at": _utc_now_iso()}
    ).eq("id", session_id).eq("user_id", user_id).execute()


def touch_session(client: Client, user_id: str, session_id: str) -> None:
    client.table("sessions").update({"updated_at": _utc_now_iso()}).eq(
        "id", session_id
    ).eq("user_id", user_id).execute()


def load_messages(
    client: Client, user_id: str, session_id: str
) -> list[dict[str, str]]:
    res = (
        client.table("chat_messages")
        .select("role,content,seq")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("seq")
        .execute()
    )
    rows = res.data or []
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def sync_chat_messages(
    client: Client,
    user_id: str,
    session_id: str,
    history: list[dict[str, str]],
) -> None:
    client.table("chat_messages").delete().eq("session_id", session_id).eq(
        "user_id", user_id
    ).execute()
    rows: list[dict[str, Any]] = []
    for i, m in enumerate(history):
        rows.append(
            {
                "session_id": session_id,
                "user_id": user_id,
                "role": m["role"],
                "content": m["content"],
                "seq": i,
            }
        )
    if rows:
        client.table("chat_messages").insert(rows).execute()


def distinct_vector_filenames(client: Client, session_id: str) -> list[str]:
    res = (
        client.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    names = {r["file_name"] for r in (res.data or []) if r.get("file_name")}
    return sorted(names)


def delete_session_cascade(
    client: Client, user_id: str, session_id: str
) -> None:
    if not session_belongs_to_user(client, user_id, session_id):
        raise PermissionError("해당 세션에 접근할 수 없습니다.")
    client.table("sessions").delete().eq("id", session_id).eq(
        "user_id", user_id
    ).execute()


def copy_session_snapshot(
    client: Client,
    user_id: str,
    source_session_id: str,
    chat_history: list[dict[str, str]],
    title: str,
) -> str | None:
    if not session_belongs_to_user(client, user_id, source_session_id):
        logger.warning("copy_session_snapshot: session not owned")
        return None
    new_id = str(uuid.uuid4())
    try:
        client.table("sessions").insert(
            {"id": new_id, "title": title, "user_id": user_id}
        ).execute()
        rows: list[dict[str, Any]] = []
        for i, m in enumerate(chat_history):
            rows.append(
                {
                    "session_id": new_id,
                    "user_id": user_id,
                    "role": m["role"],
                    "content": m["content"],
                    "seq": i,
                }
            )
        if rows:
            client.table("chat_messages").insert(rows).execute()

        vec = (
            client.table("vector_documents")
            .select("content,metadata,embedding,file_name")
            .eq("session_id", source_session_id)
            .execute()
        )
        batch: list[dict[str, Any]] = []
        for row in vec.data or []:
            emb = row["embedding"]
            batch.append(
                {
                    "session_id": new_id,
                    "content": row["content"],
                    "metadata": row.get("metadata") or {},
                    "embedding": emb,
                    "file_name": row["file_name"],
                }
            )
            if len(batch) >= 10:
                client.table("vector_documents").insert(batch).execute()
                batch.clear()
        if batch:
            client.table("vector_documents").insert(batch).execute()
        return new_id
    except Exception as exc:  # noqa: BLE001
        logger.warning("copy_session_snapshot failed: %s", exc)
        return None


def insert_vector_batch(client: Client, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    client.table("vector_documents").insert(rows).execute()


def embed_and_store_pdfs(
    client: Client,
    user_id: str,
    session_id: str,
    uploaded_files: list[Any],
    openai_key: str,
) -> list[str]:
    ensure_session_row(client, session_id, user_id)
    all_docs: list[Document] = []
    file_names: list[str] = []
    for uf in uploaded_files:
        fname = Path(uf.name).name
        suffix = Path(uf.name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            for d in pages:
                d.metadata = dict(d.metadata)
                d.metadata["file_name"] = fname
                d.metadata["session_id"] = session_id
            all_docs.extend(pages)
            file_names.append(fname)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if not all_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = splitter.split_documents(all_docs)
    for d in splits:
        d.metadata.setdefault("file_name", "unknown.pdf")
        d.metadata["session_id"] = session_id

    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        api_key=openai_key,
    )
    texts = [d.page_content for d in splits]
    metas = [d.metadata for d in splits]
    fns = [str(m.get("file_name") or "unknown.pdf") for m in metas]

    batch_size = 10
    for i in range(0, len(splits), batch_size):
        chunk_docs = splits[i : i + batch_size]
        chunk_texts = texts[i : i + batch_size]
        chunk_fns = fns[i : i + batch_size]
        vecs = embeddings.embed_documents(chunk_texts)
        rows: list[dict[str, Any]] = []
        for j, doc in enumerate(chunk_docs):
            rows.append(
                {
                    "session_id": session_id,
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "embedding": vecs[j],
                    "file_name": chunk_fns[j],
                }
            )
        insert_vector_batch(client, rows)

    touch_session(client, user_id, session_id)
    return sorted(set(file_names))


def retrieve_context(
    client: Client,
    user_id: str,
    session_id: str,
    question: str,
    openai_key: str,
    k: int = 8,
) -> str:
    if not session_belongs_to_user(client, user_id, session_id):
        return ""
    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        api_key=openai_key,
    )
    qv = embeddings.embed_query(question)
    try:
        res = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": qv,
                "match_count": k,
                "filter_session_id": session_id,
            },
        ).execute()
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC match_vector_documents failed: %s", exc)
        return ""

    parts: list[str] = []
    for row in res.data or []:
        parts.append(row.get("content") or "")
    return "\n\n".join(p for p in parts if p).strip()


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def generate_session_title(openai_key: str, user_q: str, answer: str) -> str:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, api_key=openai_key)
    prompt = (
        "다음은 채팅의 첫 질문과 첫 답변입니다. 이 대화를 대표하는 짧은 세션 제목을 "
        "한국어로 한 줄만 출력하세요 (20자 이내, 따옴표 없음, 설명 금지).\n\n"
        f"[질문]\n{user_q[:2000]}\n\n[답변]\n{answer[:4000]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
        t = remove_separators(str(raw)).strip().split("\n")[0].strip()
        return t[:80] if t else "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Title generation failed: %s", exc)
        return "새 세션"


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""
    raw = remove_separators(str(raw))
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def _init_session() -> None:
    defaults: dict[str, Any] = {
        "chat_history": [],
        "conversation_memory": [],
        "processed_names": [],
        "current_session_id": None,
        "title_generated": False,
        "vector_modal": False,
        "auth_user_id": None,
        "auth_login_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _new_workspace_session(client: Client, user_id: str) -> str:
    sid = str(uuid.uuid4())
    ensure_session_row(client, sid, user_id, "새 세션")
    return sid


def _apply_loaded_session(
    client: Client, user_id: str, session_id: str
) -> None:
    if not session_belongs_to_user(client, user_id, session_id):
        raise PermissionError("해당 세션에 접근할 수 없습니다.")
    st.session_state.current_session_id = session_id
    hist = load_messages(client, user_id, session_id)
    st.session_state.chat_history = hist
    st.session_state.conversation_memory = hist[-50:]
    st.session_state.processed_names = distinct_vector_filenames(client, session_id)
    st.session_state.title_generated = any(m["role"] == "assistant" for m in hist)


def _bootstrap_if_needed(client: Client | None, user_id: str | None) -> None:
    if not client or not user_id or st.session_state.get("current_session_id"):
        return
    try:
        sessions = fetch_sessions(client, user_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("bootstrap fetch_sessions: %s", exc)
        return
    if sessions:
        _apply_loaded_session(client, user_id, sessions[0]["id"])
    else:
        sid = _new_workspace_session(client, user_id)
        st.session_state.current_session_id = sid
        st.session_state.title_generated = False
    st.session_state.multiusers_session_pick = st.session_state.current_session_id


def _on_session_select_change() -> None:
    cfg = get_app_config()
    client = get_supabase(cfg)
    uid = st.session_state.get("auth_user_id")
    sid = st.session_state.get("multiusers_session_pick")
    if not client or not uid or not sid:
        return
    try:
        _apply_loaded_session(client, uid, sid)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Session select load failed: %s", exc)
    st.session_state.multiusers_session_pick = sid


def _logout() -> None:
    st.session_state.auth_user_id = None
    st.session_state.auth_login_id = None
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_names = []
    st.session_state.current_session_id = None
    st.session_state.title_generated = False
    if "multiusers_session_pick" in st.session_state:
        del st.session_state.multiusers_session_pick


def _render_auth_sidebar(client: Client | None) -> None:
    st.markdown("#### 계정")
    if st.session_state.auth_user_id:
        st.caption(f"로그인: **{st.session_state.auth_login_id}**")
        if st.button("로그아웃"):
            _logout()
            st.rerun()
        return

    if not client:
        st.caption("Supabase 연결 후 로그인할 수 있습니다.")
        return

    with st.expander("로그인", expanded=True):
        li = st.text_input("로그인 ID", key="mu_login_id")
        pw = st.text_input("비밀번호", type="password", key="mu_login_pw")
        if st.button("로그인", key="mu_btn_login"):
            uid, err = login_user(client, li, pw)
            if uid:
                st.session_state.auth_user_id = uid
                st.session_state.auth_login_id = li.strip()
                st.success("로그인되었습니다.")
                st.rerun()
            else:
                st.error(err)

    with st.expander("회원가입"):
        ri = st.text_input("새 로그인 ID", key="mu_reg_id")
        rp = st.text_input("새 비밀번호", type="password", key="mu_reg_pw")
        rp2 = st.text_input("비밀번호 확인", type="password", key="mu_reg_pw2")
        if st.button("회원가입", key="mu_btn_reg"):
            if rp != rp2:
                st.error("비밀번호 확인이 일치하지 않습니다.")
            else:
                ok, msg = register_user(client, ri, rp)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)


def main() -> None:
    st.set_page_config(
        page_title="재정경제부 RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )
    _init_session()

    cfg = get_app_config()
    ok, missing = env_ok(cfg)
    client = get_supabase(cfg) if ok else None
    openai_key = cfg.get("OPENAI_API_KEY", "").strip()

    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            """
<div style="text-align:center; margin:0;">
  <span style="font-size:4rem !important; font-weight:700;">
    <span style="color:#1f77b4;">재정경제부</span>
    <span style="color:#ffd700;">RAG 챗봇</span>
  </span>
</div>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()

    if not ok:
        st.warning(
            "다음 키를 Streamlit Secrets 또는 `AI-Education/.env`에 설정해 주세요: "
            + ", ".join(missing)
        )
    elif client is None:
        st.warning("Supabase 클라이언트를 만들 수 없습니다. URL/키를 확인해 주세요.")

    uid: str | None = st.session_state.get("auth_user_id")

    with st.sidebar:
        _render_auth_sidebar(client)

        if not uid:
            st.markdown("---")
            st.info("로그인 후 세션 관리·채팅·RAG를 사용할 수 있습니다.")
        else:
            _bootstrap_if_needed(client, uid)

            st.markdown("#### 세션 관리")
            sessions: list[dict[str, Any]] = []
            if client:
                try:
                    sessions = fetch_sessions(client, uid)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("fetch_sessions: %s", exc)
                    st.error(f"세션 목록을 불러오지 못했습니다: {exc}")

            id_to_title = {s["id"]: s.get("title") or "제목 없음" for s in sessions}
            ids = [s["id"] for s in sessions]

            if ids:
                pick = st.session_state.get("multiusers_session_pick")
                if pick not in ids:
                    st.session_state.multiusers_session_pick = (
                        st.session_state.current_session_id
                        if st.session_state.current_session_id in ids
                        else ids[0]
                    )

                st.selectbox(
                    "세션 선택 (선택 시 자동 로드)",
                    options=ids,
                    format_func=lambda i: id_to_title.get(i, i)[:60],
                    key="multiusers_session_pick",
                    on_change=_on_session_select_change,
                )

                if st.button("세션로드"):
                    sid = st.session_state.get("multiusers_session_pick")
                    if sid and client:
                        try:
                            _apply_loaded_session(client, uid, sid)
                            st.success("세션을 불러왔습니다.")
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(str(exc))

                if st.button("세션저장"):
                    if not client or not openai_key:
                        st.error("Supabase 또는 OPENAI_API_KEY가 필요합니다.")
                    else:
                        sid_src = st.session_state.current_session_id
                        hist = st.session_state.chat_history
                        has_u = any(m["role"] == "user" for m in hist)
                        has_a = any(m["role"] == "assistant" for m in hist)
                        if not sid_src or not (has_u and has_a):
                            st.warning(
                                "저장할 대화(질문과 답변이 각각 1개 이상)가 없습니다."
                            )
                        elif not session_belongs_to_user(client, uid, sid_src):
                            st.error("현재 세션에 대한 권한이 없습니다.")
                        else:
                            u0 = next(
                                (m["content"] for m in hist if m["role"] == "user"),
                                "",
                            )
                            a0 = next(
                                (
                                    m["content"]
                                    for m in hist
                                    if m["role"] == "assistant"
                                ),
                                "",
                            )
                            title = (
                                generate_session_title(openai_key, u0, a0)
                                if u0 and a0
                                else "저장된 세션"
                            )
                            new_sid = copy_session_snapshot(
                                client, uid, sid_src, hist, title
                            )
                            if new_sid:
                                st.success(f"새 세션으로 저장했습니다: {title}")
                                st.rerun()
                            else:
                                st.error("세션 복제에 실패했습니다.")

                if st.button("세션삭제"):
                    sid = st.session_state.get("multiusers_session_pick")
                    if sid and client:
                        try:
                            delete_session_cascade(client, uid, sid)
                            if st.session_state.current_session_id == sid:
                                nid = _new_workspace_session(client, uid)
                                st.session_state.current_session_id = nid
                                st.session_state.chat_history = []
                                st.session_state.conversation_memory = []
                                st.session_state.processed_names = []
                                st.session_state.title_generated = False
                                st.session_state.multiusers_session_pick = nid
                            st.success("세션을 삭제했습니다.")
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(str(exc))
            else:
                st.caption("저장된 세션이 없습니다. 대화를 시작하면 세션이 생성됩니다.")

            if st.button("화면초기화"):
                if client:
                    nid = _new_workspace_session(client, uid)
                    st.session_state.current_session_id = nid
                    st.session_state.multiusers_session_pick = nid
                else:
                    st.session_state.current_session_id = str(uuid.uuid4())
                st.session_state.chat_history = []
                st.session_state.conversation_memory = []
                st.session_state.processed_names = []
                st.session_state.title_generated = False
                st.rerun()

            if st.button("vectordb"):
                st.session_state.vector_modal = True

            st.markdown("#### RAG (PDF)")
            uploads = st.file_uploader(
                "PDF 파일 업로드",
                type=["pdf"],
                accept_multiple_files=True,
            )
            if st.button("파일 처리하기"):
                if not uploads:
                    st.warning("업로드된 PDF가 없습니다.")
                elif not client:
                    st.error("Supabase 연결이 필요합니다.")
                elif not openai_key:
                    st.error("OPENAI_API_KEY가 필요합니다.")
                else:
                    if not st.session_state.current_session_id:
                        st.session_state.current_session_id = _new_workspace_session(
                            client, uid
                        )
                    sid_pdf = st.session_state.current_session_id
                    if not session_belongs_to_user(client, uid, sid_pdf):
                        st.error("현재 세션에 대한 권한이 없습니다.")
                    else:
                        try:
                            names = embed_and_store_pdfs(
                                client,
                                uid,
                                sid_pdf,
                                list(uploads),
                                openai_key,
                            )
                            st.session_state.processed_names = sorted(
                                set(st.session_state.processed_names) | set(names)
                            )
                            sync_chat_messages(
                                client,
                                uid,
                                sid_pdf,
                                st.session_state.chat_history,
                            )
                            touch_session(client, uid, sid_pdf)
                            st.success("PDF 처리 및 벡터 저장이 완료되었습니다.")
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("PDF 처리 실패: %s", exc)
                            st.error(f"PDF 처리 중 오류: {exc}")

            if st.session_state.processed_names:
                st.markdown("**처리된 파일**")
                for name in st.session_state.processed_names:
                    st.text(f"- {name}")

            mem_count = len(st.session_state.conversation_memory)
            settings_text = (
                f"모델: gpt-4o-mini\n"
                f"사용자 ID: {uid[:8]}…\n"
                f"세션 ID: {st.session_state.current_session_id or '(없음)'}\n"
                f"처리된 PDF 파일 수: {len(st.session_state.processed_names)}\n"
                f"대화 기록(메시지) 수: {mem_count}"
            )
            st.text(settings_text)

    if not uid:
        return

    if st.session_state.get("vector_modal"):
        st.markdown("##### 현재 Vector DB 파일명")
        sid = st.session_state.current_session_id
        if client and sid and session_belongs_to_user(client, uid, sid):
            try:
                files = distinct_vector_filenames(client, sid)
                if files:
                    for f in files:
                        st.text(f"- {f}")
                else:
                    st.info("현재 세션에 저장된 벡터 문서가 없습니다.")
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
        elif client and sid:
            st.warning("이 세션의 벡터 목록을 볼 권한이 없습니다.")
        else:
            st.warning("Supabase 연결 또는 세션 ID가 없습니다.")
        if st.button("vectordb 닫기", key="close_vec_panel_mu"):
            st.session_state.vector_modal = False
            st.rerun()

    for msg in st.session_state.chat_history:
        role = msg["role"]
        content = remove_separators(msg["content"])
        with st.chat_message(role):
            st.markdown(content)

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input or not client or not openai_key:
        return

    if not st.session_state.current_session_id:
        st.session_state.current_session_id = _new_workspace_session(client, uid)

    sid = st.session_state.current_session_id
    if not session_belongs_to_user(client, uid, sid):
        st.error("세션 권한이 없습니다. 세션을 다시 선택해 주세요.")
        return

    ensure_session_row(client, sid, uid)

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append(
        {"role": "user", "content": user_input}
    )
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[
            -50:
        ]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        api_key=openai_key,
        streaming=True,
    )
    mini_llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        api_key=openai_key,
        streaming=False,
    )

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        try:
            mem_txt = _format_memory_block(
                st.session_state.conversation_memory[:-1]
            )
            ctx = retrieve_context(client, uid, sid, user_input, openai_key, k=8)
            if ctx:
                sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{mem_txt or "(없음)"}

[참고 문서]
{ctx}
"""
                messages = [SystemMessage(content=sys), HumanMessage(content=user_input)]
            else:
                sys = f"""{ANSWER_STYLE_SYSTEM}

[대화 맥락]
{mem_txt or "(없음)"}

참고 PDF가 없거나 검색 결과가 없습니다. 일반 지식으로 도와드리되, 한계가 있으면 밝혀 주세요.
"""
                messages = [SystemMessage(content=sys), HumanMessage(content=user_input)]

            acc = ""
            for chunk in llm.stream(messages):
                piece = getattr(chunk, "content", "") or ""
                if piece:
                    acc += piece
                    placeholder.markdown(remove_separators(acc) + "▌")
            full_answer = remove_separators(acc)

            assist_before = sum(
                1 for m in st.session_state.chat_history if m["role"] == "assistant"
            )
            if assist_before == 0 and full_answer.strip():
                title = generate_session_title(openai_key, user_input, full_answer)
                update_session_title(client, uid, sid, title)
                st.session_state.title_generated = True

            follow = _generate_followup_section(mini_llm, user_input, full_answer)
            if follow:
                full_answer += follow
            full_answer = remove_separators(full_answer)
            placeholder.markdown(full_answer)

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = (
                f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n`{exc}`"
            )
            placeholder.markdown(remove_separators(full_answer))

        st.session_state.chat_history.append(
            {"role": "assistant", "content": full_answer}
        )
        st.session_state.conversation_memory.append(
            {"role": "assistant", "content": full_answer}
        )
        if len(st.session_state.conversation_memory) > 50:
            st.session_state.conversation_memory = (
                st.session_state.conversation_memory[-50:]
            )

        try:
            sync_chat_messages(client, uid, sid, st.session_state.chat_history)
            touch_session(client, uid, sid)
        except Exception as exc:  # noqa: BLE001
            logger.warning("autosave failed: %s", exc)


if __name__ == "__main__":
    main()

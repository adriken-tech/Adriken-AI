# app.py
# Adriken AI — Streamlit + Ollama (local) + mentors.json
# NOTE: This version REMOVES hard-coded mentors and loads them from mentors.json

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st


# =========================
# Config
# =========================
APP_TITLE = "Adriken AI"
TAGLINE = "Private local AI • Built for founders • No cloud costs"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.getenv("ADR_MODEL", "phi3:mini")
MENTORS_PATH = os.getenv("MENTORS_PATH", "mentors.json")

# Streaming settings (helps prevent "half baked" answers)
STREAM_TIMEOUT_S = 180
STREAM_READ_CHUNK = 8192

# WhatsApp default message template
WA_TEMPLATE = (
    "Hi {name}, I found you on Adriken AI. I'd like to book a mentorship session.\n"
    "Topic: {topic}\n"
    "My location: {location}\n"
    "My budget: {budget}\n"
)


# =========================
# UI: Page + Styles
# =========================
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🟦",  # Futuristic minimal icon (replace brain)
    layout="wide",
)

CUSTOM_CSS = """
<style>
  /* Layout */
  .block-container { padding-top: 2.2rem; padding-bottom: 1.5rem; max-width: 980px; }
  /* Hide Streamlit default menu/footer */
  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
  header {visibility: hidden;}

  /* Header */
  .adr-header { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom: 10px; }
  .adr-brand { display:flex; align-items:center; gap:12px; }
  .adr-logo { width:44px; height:44px; border-radius: 14px; background: radial-gradient(circle at 30% 30%, #8b5cf6, #06b6d4 55%, #22c55e); box-shadow: 0 10px 30px rgba(0,0,0,0.08);}
  .adr-title { font-size: 28px; font-weight: 800; letter-spacing: -0.02em; margin:0; }
  .adr-sub { color:#6b7280; font-size: 13px; margin-top: 2px; }

  /* Status pills */
  .adr-pills { display:flex; gap:10px; align-items:center; }
  .pill { display:inline-flex; align-items:center; gap:8px; border:1px solid #e5e7eb; padding:6px 12px; border-radius: 999px; background:#fff; font-size: 12px; color:#374151;}
  .dot { width:8px; height:8px; border-radius:999px; background:#22c55e; display:inline-block;}
  .dot-gray { background:#9ca3af; }

  /* Chat bubbles */
  .chat-wrap { margin-top: 14px; }
  .bubble {
    border: 1px solid #edf2f7;
    background: #ffffff;
    border-radius: 14px;
    padding: 14px 14px;
    margin: 10px 0;
    box-shadow: 0 10px 30px rgba(0,0,0,0.04);
  }
  .bubble.user { background: #eef2ff; border-color:#e5e7eb; }
  .bubble .meta { display:flex; align-items:center; gap:10px; margin-bottom: 8px; color:#6b7280; font-size: 12px; }
  .avatar {
    width: 20px; height: 20px; border-radius: 6px;
    display:inline-flex; align-items:center; justify-content:center;
    font-size: 12px; font-weight: 700;
    background:#111827; color:#fff;
  }
  .avatar.bot { background:#10b981; }
  .content { color:#111827; font-size: 14px; line-height: 1.55; }

  /* Mentor cards */
  .mentor-section { margin-top: 18px; padding-top: 14px; border-top: 1px solid #eef2f7; }
  .mentor-title { font-size: 22px; font-weight: 800; margin: 0 0 4px 0; }
  .mentor-sub { color:#6b7280; font-size: 12px; margin-bottom: 12px; }
  .mentor-card {
    border: 1px solid #eef2f7;
    background: #ffffff;
    border-radius: 14px;
    padding: 14px 14px;
    margin: 10px 0;
    box-shadow: 0 10px 30px rgba(0,0,0,0.03);
  }
  .mentor-row { display:flex; align-items:flex-start; justify-content:space-between; gap: 12px; }
  .mentor-name { font-size: 15px; font-weight: 800; margin:0; }
  .mentor-field { color:#6b7280; font-size: 12px; margin: 2px 0 8px 0; }
  .mentor-line { color:#111827; font-size: 12.5px; margin: 3px 0; }
  .price { font-size: 12px; color:#111827; font-weight: 700; }
  .kbd { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; background:#f3f4f6; padding: 2px 6px; border-radius: 8px; font-size: 12px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =========================
# Helpers
# =========================
def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def load_mentors(path: str) -> List[Dict[str, Any]]:
    """
    Loads mentors from a JSON file.
    Expected schema is a list of objects like:
      { id, name, field, experience, availability, price_ksh, whatsapp_number, tags[] }
    """
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            # normalize
            for m in data:
                if "tags" in m and not isinstance(m["tags"], list):
                    m["tags"] = [str(m["tags"])]
            return data
    except Exception:
        return []
    return []


def ollama_is_up(base_url: str) -> bool:
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=3)
        return r.ok
    except Exception:
        return False


def build_whatsapp_link(phone_e164: str, message: str) -> str:
    # WhatsApp wa.me expects digits only
    digits = re.sub(r"\D+", "", phone_e164 or "")
    # URL encode minimal
    from urllib.parse import quote

    return f"https://wa.me/{digits}?text={quote(message)}"


def looks_like_business_query(text: str) -> bool:
    t = text.lower()
    keys = ["business", "idea", "ideas", "start", "startup", "budget", "ksh", "shop", "sell", "profit"]
    return any(k in t for k in keys)


def looks_like_it_support_query(text: str) -> bool:
    t = text.lower()
    keys = ["wifi", "wi-fi", "windows", "router", "internet", "network", "laptop", "pc", "error", "slow", "disconnect"]
    return any(k in t for k in keys)


def infer_intent(text: str) -> str:
    """
    Very lightweight intent detection.
    Returns: "business" | "it_support" | "general"
    """
    b = looks_like_business_query(text)
    it = looks_like_it_support_query(text)
    if b and not it:
        return "business"
    if it and not b:
        return "it_support"
    if b and it:
        # prefer IT support if explicit device/network words present
        return "it_support"
    return "general"


def pick_mentors_for_query(mentors: List[Dict[str, Any]], user_text: str, max_n: int = 4) -> List[Dict[str, Any]]:
    """
    Picks mentors by simple keyword matching on tags/field/experience.
    """
    if not mentors:
        return []

    q = user_text.lower()
    scored: List[Tuple[int, Dict[str, Any]]] = []

    for m in mentors:
        score = 0
        field = str(m.get("field", "")).lower()
        exp = str(m.get("experience", "")).lower()
        tags = [str(x).lower() for x in (m.get("tags") or [])]

        # boosts
        for token in tags:
            if token and token in q:
                score += 4
        for token in field.split():
            if token and token in q:
                score += 2
        for token in exp.split():
            if token and token in q:
                score += 1

        # if business request but no match, still show some mentors
        scored.append((score, m))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [m for s, m in scored if s > 0][:max_n]

    # fallback: show top few (curated order) if nothing matched
    if not top:
        top = [m for _, m in scored[:max_n]]

    return top


def normalize_length_choice(choice: str) -> str:
    c = (choice or "").lower().strip()
    if c in {"short", "medium", "long"}:
        return c
    return "short"


def length_to_system_hint(choice: str) -> str:
    c = normalize_length_choice(choice)
    if c == "short":
        return "Keep it concise, answer directly, avoid extra fluff."
    if c == "medium":
        return "Give a clear structured answer with steps and brief rationale."
    return "Be thorough, structured, and include edge cases and next steps."


# =========================
# Ollama streaming (prevents cut-offs)
# =========================
def ollama_chat_stream(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout_s: int = STREAM_TIMEOUT_S,
) -> str:
    """
    Streams response from Ollama /api/chat and returns full text.
    Uses stream=True and accumulates deltas. If stream breaks, returns what we have + a notice.
    """
    url = f"{base_url}/api/chat"
    payload = {"model": model, "messages": messages, "stream": True}

    full = []
    try:
        with requests.post(url, json=payload, stream=True, timeout=timeout_s) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=STREAM_READ_CHUNK, decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if "message" in obj and isinstance(obj["message"], dict):
                    delta = obj["message"].get("content", "")
                    if delta:
                        full.append(delta)
                if obj.get("done") is True:
                    break
    except Exception as e:
        partial = "".join(full).strip()
        if partial:
            return partial + "\n\n(⚠️ Connection to Ollama interrupted — showing partial output.)"
        raise e

    return "".join(full).strip()


# =========================
# Session State
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role":"user"/"assistant","content":"..."}]

if "model" not in st.session_state:
    st.session_state.model = DEFAULT_MODEL

if "response_len" not in st.session_state:
    st.session_state.response_len = "Short"

if "mentors" not in st.session_state:
    st.session_state.mentors = load_mentors(MENTORS_PATH)


# =========================
# Header
# =========================
is_up = ollama_is_up(OLLAMA_URL)

st.markdown(
    f"""
<div class="adr-header">
  <div class="adr-brand">
    <div class="adr-logo"></div>
    <div>
      <div class="adr-title">{APP_TITLE}</div>
      <div class="adr-sub">{TAGLINE}</div>
    </div>
  </div>
  <div class="adr-pills">
    <div class="pill"><span class="dot"></span> Local</div>
    <div class="pill"><span class="dot {'dot-gray' if not is_up else ''}"></span> {'Ready' if is_up else 'Offline'}</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# Minimal controls (keep this UI)
c1, c2, c3 = st.columns([1.2, 1.0, 1.4], vertical_alignment="center")
with c1:
    st.session_state.response_len = st.selectbox(
        "Response length",
        ["Short", "Medium", "Long"],
        index=["Short", "Medium", "Long"].index(st.session_state.response_len),
        label_visibility="visible",
    )
with c2:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
with c3:
    st.text_input("Model", value=st.session_state.model, key="model", label_visibility="visible", disabled=True)

st.divider()


# =========================
# Render chat
# =========================
def render_message(role: str, content: str) -> None:
    is_user = role == "user"
    avatar_label = "You" if is_user else "Adriken"
    avatar_class = "" if is_user else "bot"
    bubble_class = "user" if is_user else "bot"

    st.markdown(
        f"""
<div class="bubble {bubble_class}">
  <div class="meta">
    <span class="avatar {avatar_class}">{'👤' if is_user else '🤖'}</span>
    <span><b>{avatar_label}</b></span>
  </div>
  <div class="content">{content}</div>
</div>
""",
        unsafe_allow_html=True,
    )


# Render existing messages
for m in st.session_state.messages:
    # Escape HTML minimally by replacing < and >
    safe = (m["content"] or "").replace("<", "&lt;").replace(">", "&gt;")
    # Convert newlines to <br>
    safe = safe.replace("\n", "<br>")
    render_message(m["role"], safe)


# =========================
# Mentor section renderer
# =========================
def render_mentor_section(mentors_to_show: List[Dict[str, Any]], last_user_text: str) -> None:
    if not mentors_to_show:
        return

    st.markdown('<div class="mentor-section">', unsafe_allow_html=True)
    st.markdown(f'<div class="mentor-title">Talk to a real mentor (optional)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mentor-sub">Adriken can connect you to experienced operators. Booking happens on WhatsApp.</div>',
        unsafe_allow_html=True,
    )

    # Lightweight info extracted from last_user_text (optional)
    location = "Not specified"
    budget = "Not specified"
    # Try to extract KSh budget
    m_budget = re.search(r"(ksh|kes)\s*([\d,]+)", last_user_text.lower())
    if m_budget:
        budget = f"KSh {m_budget.group(2)}"
    # Try to infer a location after "in ..."
    m_loc = re.search(r"\bin\s+([a-zA-Z\s]{2,30})", last_user_text)
    if m_loc:
        location = m_loc.group(1).strip()

    topic = last_user_text.strip()[:120] if last_user_text.strip() else "General mentorship"

    for m in mentors_to_show:
        name = m.get("name", "Mentor")
        field = m.get("field", "")
        exp = m.get("experience", "")
        avail = m.get("availability", "")
        price = safe_int(m.get("price_ksh", 0), 0)
        phone = str(m.get("whatsapp_number", "")).strip()

        msg = WA_TEMPLATE.format(name=name, topic=topic, location=location, budget=budget)
        wa_link = build_whatsapp_link(phone, msg) if phone else "#"

        st.markdown(
            f"""
<div class="mentor-card">
  <div class="mentor-row">
    <div>
      <div class="mentor-name">{name}</div>
      <div class="mentor-field">{field}</div>
      <div class="mentor-line"><b>Experience:</b> {exp}</div>
      <div class="mentor-line"><b>Availability:</b> {avail}</div>
    </div>
    <div class="price">KSh {price:,}/session</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.link_button("📲 Book on WhatsApp", wa_link)

    st.caption("Get advice from someone who has been where you want to be today.")
    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# Input box
# =========================
prompt = st.chat_input("Ask Adriken...")


def build_messages_for_model(user_text: str, response_len: str) -> List[Dict[str, str]]:
    """
    Creates model messages with a compact system instruction that:
    - reduces unnecessary questions
    - prevents loops
    - avoids "half baked" cutoffs by requiring final formatted answer
    """
    len_hint = length_to_system_hint(response_len)

    system = (
        "You are Adriken AI, a practical assistant for founders and IT troubleshooting.\n"
        "Rules:\n"
        "1) Do NOT repeat questions already answered in the chat.\n"
        "2) Ask at most 2 clarifying questions ONLY if absolutely required.\n"
        "3) If enough info is available, provide the solution immediately.\n"
        "4) Always finish your answer; do not stop mid-list.\n"
        f"5) Output style: {len_hint}\n"
    )

    out = [{"role": "system", "content": system}]

    # include short window of conversation to keep it fast + avoid confusion
    history = st.session_state.messages[-10:]
    out.extend(history)
    out.append({"role": "user", "content": user_text})
    return out


if prompt:
    # Store user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Re-render the last user bubble immediately
    render_message("user", prompt.replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>"))

    # If Ollama down, show error bubble
    if not is_up:
        render_message(
            "assistant",
            "Adriken AI runs with a **local AI engine**.\n\n"
            "To enable AI responses install and run **Ollama** on your computer.\n\n"
            "👉 https://ollama.com",
        )
        st.stop()

    # Call Ollama
    with st.spinner("Thinking..."):
        try:
            msgs = build_messages_for_model(prompt, st.session_state.response_len)
            answer = ollama_chat_stream(OLLAMA_URL, st.session_state.model, msgs, timeout_s=STREAM_TIMEOUT_S)
        except Exception as e:
            answer = f"⚠️ Error talking to Ollama: {e}"

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Render assistant message
    safe_ans = answer.replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
    render_message("assistant", safe_ans)

    # Mentor suggestion logic (only when it makes sense)
    mentors = st.session_state.mentors
    if mentors:
        intent = infer_intent(prompt)
        # Show mentors mainly for business/entrepreneurship queries
        show = False
        if intent == "business":
            show = True
        elif intent == "general" and ("mentor" in prompt.lower() or "coach" in prompt.lower()):
            show = True

        if show:
            chosen = pick_mentors_for_query(mentors, prompt, max_n=4)
            render_mentor_section(chosen, prompt)
"""
Nova Agent — a colorful glassmorphic Streamlit UI for a LangGraph ReAct agent
with calculator + current_time tools, backed by Groq's Llama 3.3 70B.
"""

import os
import datetime
import uuid

import streamlit as st
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq

load_dotenv()

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Nova Agent",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Styling — dark, glassmorphic, gradient-accented
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Space Grotesk', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 15% 20%, #1b1030 0%, #0d0a1a 45%, #070510 100%);
        color: #e8e6f5;
    }

    /* Hide default Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Hero header */
    .hero {
        padding: 1.6rem 2rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        background: linear-gradient(135deg, rgba(139,92,246,0.18), rgba(236,72,153,0.14));
        border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(14px);
        box-shadow: 0 8px 32px rgba(139,92,246,0.15);
    }
    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #f472b6, #60a5fa);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 6s linear infinite;
    }
    @keyframes shine {
        to { background-position: 200% center; }
    }
    .hero p {
        margin: 0.35rem 0 0 0;
        color: #b8b3d1;
        font-size: 0.95rem;
    }

    /* Chat bubbles */
    .chat-row { display: flex; margin: 0.9rem 0; }
    .chat-row.user { justify-content: flex-end; }
    .chat-row.assistant { justify-content: flex-start; }

    .bubble {
        max-width: 72%;
        padding: 0.85rem 1.15rem;
        border-radius: 18px;
        line-height: 1.55;
        font-size: 0.96rem;
        box-shadow: 0 4px 18px rgba(0,0,0,0.25);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .bubble.user {
        background: linear-gradient(135deg, #7c3aed, #db2777);
        color: white;
        border-bottom-right-radius: 4px;
    }
    .bubble.assistant {
        background: rgba(255,255,255,0.06);
        color: #ece9f9;
        border-bottom-left-radius: 4px;
    }
    .role-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.6;
        margin-bottom: 0.3rem;
        font-weight: 600;
    }

    /* Tool call chip */
    .tool-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(96,165,250,0.14);
        border: 1px solid rgba(96,165,250,0.35);
        color: #93c5fd;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-family: 'JetBrains Mono', monospace;
        margin: 0.4rem 0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #150d28, #0b0817);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #c4b5fd;
    }

    .stat-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
    }
    .stat-card .label { font-size: 0.72rem; color: #9c96bd; text-transform: uppercase; letter-spacing: 0.05em; }
    .stat-card .value { font-size: 1.05rem; font-weight: 600; color: #e8e6f5; margin-top: 0.15rem; }

    /* Chat input */
    .stChatInput textarea, [data-testid="stChatInput"] textarea {
        background: rgba(255,255,255,0.06) !important;
        color: #e8e6f5 !important;
        border-radius: 14px !important;
    }

    div[data-testid="stChatInput"] {
        border-top: 1px solid rgba(255,255,255,0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------
@tool
def calculator(expression: str):
    """Evaluate a mathematical expression."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception:
        return "Error: Invalid expression"


@tool
def current_time():
    """Get current date and time."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


TOOLS = [calculator, current_time]
TOOL_ICONS = {"calculator": "🧮", "current_time": "🕒"}

# ----------------------------------------------------------------------------
# Agent (cached across reruns)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_agent(api_key: str, model_name: str, temperature: float):
    llm = ChatGroq(model=model_name, temperature=temperature, groq_api_key=api_key)
    checkpointer = MemorySaver()
    return create_react_agent(model=llm, tools=TOOLS, checkpointer=checkpointer)


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []  # list of {"role": ..., "content": ..., "tools": [...]}
if "tool_calls_count" not in st.session_state:
    st.session_state.tool_calls_count = 0

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    default_key = os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input("Groq API Key", value=default_key, type="password")

    model_name = st.selectbox(
        "Model",
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        index=0,
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.05)

    st.markdown("---")
    st.markdown("### 🛠️ Available Tools")
    st.markdown(
        """
        <div class="tool-chip">🧮 calculator</div><br/>
        <div class="tool-chip">🕒 current_time</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="label">Messages</div>
            <div class="value">{len(st.session_state.history)}</div>
        </div>
        <div class="stat-card">
            <div class="label">Tool Calls</div>
            <div class="value">{st.session_state.tool_calls_count}</div>
        </div>
        <div class="stat-card">
            <div class="label">Thread ID</div>
            <div class="value" style="font-size:0.75rem;">{st.session_state.thread_id[:8]}...</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.tool_calls_count = 0
        st.rerun()

# ----------------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>✨ Nova Agent</h1>
        <p>A ReAct agent with math + time tools, powered by Groq Llama 3.3 70B and LangGraph memory.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not api_key:
    st.warning("Enter your Groq API key in the sidebar to start chatting.")
    st.stop()

agent = build_agent(api_key, model_name, temperature)

# ----------------------------------------------------------------------------
# Render chat history
# ----------------------------------------------------------------------------
for msg in st.session_state.history:
    role = msg["role"]
    if role == "user":
        st.markdown(
            f"""
            <div class="chat-row user">
                <div>
                    <div class="role-label" style="text-align:right;">You</div>
                    <div class="bubble user">{msg["content"]}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        tool_html = ""
        for t in msg.get("tools", []):
            icon = TOOL_ICONS.get(t, "🔧")
            tool_html += f'<div class="tool-chip">{icon} used {t}</div>'
        st.markdown(
            f"""
            <div class="chat-row assistant">
                <div>
                    <div class="role-label">Nova</div>
                    {tool_html}
                    <div class="bubble assistant">{msg["content"]}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# Chat input
# ----------------------------------------------------------------------------
user_input = st.chat_input("Ask Nova anything — try a calculation or the time...")

if user_input:
    st.session_state.history.append({"role": "user", "content": user_input})

    with st.spinner("Nova is thinking..."):
        response = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={"configurable": {"thread_id": st.session_state.thread_id}},
        )

        used_tools = []
        for m in response["messages"]:
            if isinstance(m, ToolMessage):
                used_tools.append(m.name)
                st.session_state.tool_calls_count += 1

        final_content = response["messages"][-1].content

    st.session_state.history.append(
        {"role": "assistant", "content": final_content, "tools": used_tools}
    )
    st.rerun()
"""
app.py
------
DevOpsGPT – AI-powered DevOps Assistant
Streamlit frontend + LangChain agent wired to AWS Bedrock (Amazon Nova).

Run with:
    streamlit run app.py

Required environment variables:
    AWS_REGION          – AWS region (default: us-east-1)
    AWS_ACCESS_KEY_ID   – (if not using instance role / SSO)
    AWS_SECRET_ACCESS_KEY
"""

import os
import sys
from pathlib import Path

import streamlit as st
from langchain_aws import ChatBedrock
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import AIMessage, HumanMessage

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so `tools` imports correctly when
# Streamlit changes the working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure the generated/ directory exists
(PROJECT_ROOT / "generated").mkdir(exist_ok=True)

from tools import TerraformGeneratorTool, LogAnalyzerTool, MonitoringAdvisorTool  # noqa: E402

# ---------------------------------------------------------------------------
# Page config – must be the FIRST Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DevOpsGPT",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS – ChatGPT-inspired dark theme with premium feel
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Root Variables ── */
    :root {
        --bg-primary:   #0d1117;
        --bg-secondary: #161b22;
        --bg-surface:   #1c2128;
        --bg-input:     #21262d;
        --accent:       #238636;
        --accent-light: #2ea043;
        --accent-blue:  #388bfd;
        --border:       #30363d;
        --text-primary: #e6edf3;
        --text-muted:   #8b949e;
        --user-bubble:  #1f3a5f;
        --bot-bubble:   #1c2128;
        --radius:       12px;
    }

    /* ── Global reset ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
        background-color: var(--bg-primary) !important;
        color: var(--text-primary) !important;
    }

    /* ── Hide default Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Scrollable chat area ── */
    .chat-container {
        max-height: 65vh;
        overflow-y: auto;
        padding: 1rem 0;
        scroll-behavior: smooth;
    }

    /* ── Chat bubbles ── */
    .chat-message {
        display: flex;
        gap: 12px;
        margin-bottom: 1.2rem;
        animation: fadeSlideIn 0.3s ease;
    }
    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .chat-message.user   { flex-direction: row-reverse; }
    .chat-avatar {
        width: 36px; height: 36px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 18px; flex-shrink: 0;
        background: var(--bg-surface);
        border: 1px solid var(--border);
    }
    .chat-bubble {
        max-width: 75%;
        padding: 0.75rem 1rem;
        border-radius: var(--radius);
        line-height: 1.6;
        font-size: 0.92rem;
        border: 1px solid var(--border);
    }
    .chat-message.user   .chat-bubble { background: var(--user-bubble); border-color: #1f4a7a; }
    .chat-message.bot    .chat-bubble { background: var(--bot-bubble);  border-color: var(--border); }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: var(--bg-secondary) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] .block-container { padding-top: 1.5rem !important; }

    /* ── Input area ── */
    [data-testid="stChatInput"] > div {
        background: var(--bg-input) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--text-primary) !important;
    }

    /* ── Metrics cards ── */
    [data-testid="stMetric"] {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 0.75rem 1rem;
    }

    /* ── Tool pills ── */
    .tool-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .pill-terraform  { background: #7c3aed22; color: #a78bfa; border: 1px solid #7c3aed55; }
    .pill-log        { background: #dc262622; color: #fca5a5; border: 1px solid #dc262655; }
    .pill-monitoring { background: #05966922; color: #6ee7b7; border: 1px solid #05966955; }

    /* ── Headings ── */
    h1 { font-weight: 700 !important; font-size: 1.6rem !important; }
    h2 { font-weight: 600 !important; }
    h3 { font-weight: 500 !important; }

    /* ── Code blocks ── */
    pre, code {
        font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        font-size: 0.82rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# ── Bedrock LLM setup ──
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_llm() -> ChatBedrock:
    """Initialise ChatBedrock with Amazon Nova Lite via environment variables."""
    aws_region = os.environ.get("AWS_REGION", "us-east-1")
    return ChatBedrock(
        model_id="amazon.nova-lite-v1:0",   # Amazon Nova Lite
        region_name=aws_region,
        model_kwargs={
            "max_tokens": 4096,
            "temperature": 0.2,
        },
    )

# ---------------------------------------------------------------------------
# ── LangChain Agent setup ──
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_agent_executor() -> AgentExecutor:
    """Build the LangChain tool-calling agent with all three DevOps tools."""
    llm = get_llm()

    # Instantiate tools with the shared LLM
    tools = [
        TerraformGeneratorTool(llm=llm),
        LogAnalyzerTool(llm=llm),
        MonitoringAdvisorTool(llm=llm),
    ]

    # System prompt that guides tool selection
    system_message = (
        "You are DevOpsGPT, an expert AI DevOps assistant. "
        "You have three specialised tools:\n"
        "  1. terraform_generator – generates IaC Terraform code from descriptions\n"
        "  2. log_analyzer        – analyses logs for root cause and fixes\n"
        "  3. monitoring_advisor  – analyses metrics and gives recommendations\n\n"
        "Always choose the most appropriate tool based on the user's request. "
        "If the user's message contains log lines, use log_analyzer. "
        "If the user mentions metrics (CPU, memory, disk, etc.), use monitoring_advisor. "
        "If the user describes infrastructure to build, use terraform_generator. "
        "Respond in clear, structured markdown. Be concise, technical, and actionable."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_message),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )

# ---------------------------------------------------------------------------
# ── Session state initialisation ──
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []   # list of {"role": "user"|"assistant", "content": str}

if "tool_stats" not in st.session_state:
    st.session_state.tool_stats = {
        "terraform": 0,
        "log":       0,
        "monitoring": 0,
    }

# ---------------------------------------------------------------------------
# ── Sidebar ──
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding-bottom:1rem;'>
          <div style='font-size:3rem;'>🤖</div>
          <h1 style='margin:0; font-size:1.4rem; font-weight:700;'>DevOpsGPT</h1>
          <p style='color:#8b949e; font-size:0.8rem; margin:4px 0 0;'>
            AI-Powered DevOps Assistant
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Model info ──
    st.markdown("#### 🧠 Model")
    st.markdown(
        """
        <div style='background:#1c2128; border:1px solid #30363d; border-radius:8px;
                    padding:10px 14px; font-size:0.82rem;'>
          <b>Amazon Nova Lite</b><br>
          <span style='color:#8b949e;'>via AWS Bedrock</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Tool usage stats ──
    st.markdown("#### 📊 Session Stats")
    col1, col2, col3 = st.columns(3)
    col1.metric("🏗️ TF", st.session_state.tool_stats["terraform"])
    col2.metric("📋 Log", st.session_state.tool_stats["log"])
    col3.metric("📈 Mon", st.session_state.tool_stats["monitoring"])

    st.divider()

    # ── Quick examples ──
    st.markdown("#### ⚡ Quick Examples")

    example_prompts = {
        "🏗️ Terraform": "Generate Terraform code for a VPC with 2 public and 2 private subnets, an internet gateway, and NAT gateway in us-east-1",
        "📋 Logs": "Analyse these logs:\n2024-01-15 ERROR: Connection refused to database host db.internal:5432\n2024-01-15 ERROR: Max retries exceeded\n2024-01-15 FATAL: Application shutting down",
        "📈 Metrics": "Analyse these metrics: CPU: 94%, Memory: 89%, Disk: 78%, Network In: 850 Mbps, Error Rate: 5.2%, p99 Latency: 3200ms",
    }

    for label, prompt in example_prompts.items():
        if st.button(label, use_container_width=True, key=f"ex_{label}"):
            st.session_state._inject_prompt = prompt

    st.divider()

    # ── Clear chat ──
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.tool_stats = {"terraform": 0, "log": 0, "monitoring": 0}
        st.rerun()

    st.divider()

    # ── AWS config status ──
    aws_region = os.environ.get("AWS_REGION", "us-east-1")
    has_key    = bool(os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("AWS_PROFILE"))
    st.markdown("#### ☁️ AWS Config")
    st.markdown(
        f"""
        <div style='font-size:0.8rem;'>
          <div>Region: <code>{aws_region}</code></div>
          <div>Auth: {'<span style="color:#2ea043">✔ detected</span>' if has_key
                       else '<span style="color:#f0883e">⚠ check env vars</span>'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# ── Main area header ──
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div style='border-bottom: 1px solid #30363d; padding-bottom: 1rem; margin-bottom: 1.5rem;'>
      <h1 style='margin:0;'>🤖 DevOpsGPT</h1>
      <p style='color:#8b949e; margin:4px 0 0; font-size:0.9rem;'>
        Your AI-powered DevOps assistant — Terraform · Log Analysis · Monitoring
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Tool capability badges ──
st.markdown(
    """
    <div style='margin-bottom:1.5rem;'>
      <span class='tool-pill pill-terraform'>🏗️ Terraform Generator</span>
      <span class='tool-pill pill-log'>📋 Log Analyzer</span>
      <span class='tool-pill pill-monitoring'>📈 Monitoring Advisor</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# ── Chat history rendering ──
# ---------------------------------------------------------------------------
chat_placeholder = st.container()

with chat_placeholder:
    if not st.session_state.messages:
        st.markdown(
            """
            <div style='text-align:center; padding: 3rem 0; color:#8b949e;'>
              <div style='font-size:3rem; margin-bottom:1rem;'>👋</div>
              <h3 style='color:#e6edf3;'>Welcome to DevOpsGPT!</h3>
              <p>I can help you with:</p>
              <ul style='list-style:none; padding:0;'>
                <li>🏗️ <b>Terraform</b> – describe your infra, get IaC code</li>
                <li>📋 <b>Logs</b> – paste logs, get root cause &amp; fixes</li>
                <li>📈 <b>Metrics</b> – share metrics, get health analysis</li>
              </ul>
              <p style='font-size:0.85rem;'>Use the Quick Examples in the sidebar to get started!</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for msg in st.session_state.messages:
            role    = msg["role"]
            content = msg["content"]
            if role == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(content)
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(content)

# ---------------------------------------------------------------------------
# ── Handle sidebar quick-prompt injection ──
# ---------------------------------------------------------------------------
if "_inject_prompt" in st.session_state:
    user_input = st.session_state.pop("_inject_prompt")
else:
    user_input = None

# ---------------------------------------------------------------------------
# ── Chat input ──
# ---------------------------------------------------------------------------
typed_input = st.chat_input(
    "Ask me anything DevOps — describe infrastructure, paste logs, or share metrics…"
)

# Merge typed input with injected prompt (typed takes priority)
user_input = typed_input or user_input

if user_input:
    # ── Append and display user message ──
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # ── Build LangChain chat history (exclude current message) ──
    lc_history = []
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            lc_history.append(HumanMessage(content=m["content"]))
        else:
            lc_history.append(AIMessage(content=m["content"]))

    # ── Run agent ──
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🔍 Thinking…"):
            try:
                agent_executor = get_agent_executor()
                result = agent_executor.invoke({
                    "input": user_input,
                    "chat_history": lc_history,
                })
                response = result.get("output", "I encountered an issue. Please try again.")

                # ── Update tool stats based on keywords in the response ──
                resp_lower = response.lower()
                if "main.tf" in resp_lower or "terraform" in user_input.lower():
                    st.session_state.tool_stats["terraform"] += 1
                if "severity" in resp_lower or "root cause" in resp_lower:
                    st.session_state.tool_stats["log"] += 1
                if "overall_status" in resp_lower or "metric" in user_input.lower():
                    st.session_state.tool_stats["monitoring"] += 1

            except Exception as exc:
                response = (
                    f"❌ **Error:** {exc}\n\n"
                    f"Please check your AWS credentials and region configuration."
                )

        st.markdown(response)

    # ── Persist assistant message ──
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()

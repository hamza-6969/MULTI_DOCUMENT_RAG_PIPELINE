import streamlit as st
from main import build_vectorstore, build_app, ask_question
import base64

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
def load_custom_css():
    """Load modern dark theme CSS with professional styling."""
    css = """
    <style>
    * {
        margin: 0;
        padding: 0;
    }
    
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Roboto", "Oxygen",
            "Ubuntu", "Cantarell", "Fira Sans", "Droid Sans", "Helvetica Neue",
            sans-serif;
    }
    
    /* Main page background */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0f1e 0%, #1a1a2e 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #16213e 0%, #0f3460 100%);
    }
    
    /* Remove default padding */
    [data-testid="stAppViewContainer"] > .stMainBlockContainer {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Cards/Containers */
    .card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(100, 200, 255, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        transition: all 0.3s ease;
    }
    
    .card:hover {
        border-color: rgba(100, 200, 255, 0.4);
        background: rgba(255, 255, 255, 0.03);
        box-shadow: 0 8px 32px rgba(100, 200, 255, 0.1);
    }
    
    /* Hero section */
    .hero-section {
        text-align: center;
        padding: 3rem 2rem;
        background: linear-gradient(135deg, rgba(100, 200, 255, 0.1) 0%, rgba(138, 43, 226, 0.05) 100%);
        border-radius: 16px;
        border: 1px solid rgba(100, 200, 255, 0.2);
        margin-bottom: 3rem;
        box-shadow: 0 20px 60px rgba(100, 200, 255, 0.05);
    }
    
    .hero-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #64c8ff 0%, #8a2be2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        color: rgba(255, 255, 255, 0.7);
        margin-bottom: 1rem;
        font-weight: 500;
    }
    
    .hero-description {
        font-size: 0.95rem;
        color: rgba(255, 255, 255, 0.5);
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.6;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #fff;
        margin-bottom: 1.5rem;
        margin-top: 2rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    
    .section-header-icon {
        font-size: 2rem;
    }
    
    /* Workflow steps */
    .workflow-container {
        display: flex;
        gap: 2rem;
        margin-bottom: 2rem;
        flex-wrap: wrap;
        justify-content: center;
    }
    
    .workflow-step {
        flex: 1;
        min-width: 150px;
        text-align: center;
        padding: 1.5rem 1rem;
        background: rgba(100, 200, 255, 0.05);
        border: 1px solid rgba(100, 200, 255, 0.2);
        border-radius: 12px;
        transition: all 0.3s ease;
    }
    
    .workflow-step:hover {
        border-color: rgba(100, 200, 255, 0.6);
        background: rgba(100, 200, 255, 0.1);
    }
    
    .workflow-step-number {
        font-size: 2rem;
        font-weight: 800;
        color: #64c8ff;
        margin-bottom: 0.5rem;
    }
    
    .workflow-step-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #fff;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #64c8ff 0%, #8a2be2 100%);
        color: #fff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 1.5rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 8px 24px rgba(100, 200, 255, 0.2) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 32px rgba(100, 200, 255, 0.3) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) !important;
    }
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(100, 200, 255, 0.3) !important;
        color: #fff !important;
        border-radius: 8px !important;
        padding: 0.75rem 1rem !important;
        font-size: 0.95rem !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: #64c8ff !important;
        box-shadow: 0 0 0 3px rgba(100, 200, 255, 0.2) !important;
        background: rgba(255, 255, 255, 0.07) !important;
    }
    
    .stTextInput > div > div > input::placeholder,
    .stTextArea > div > div > textarea::placeholder {
        color: rgba(255, 255, 255, 0.4) !important;
    }
    
    /* File uploader */
    .stFileUploader {
        background: rgba(100, 200, 255, 0.05) !important;
        border: 2px dashed rgba(100, 200, 255, 0.3) !important;
        border-radius: 12px !important;
    }
    
    /* Status messages */
    .stSuccess {
        background-color: rgba(34, 197, 94, 0.1) !important;
        border-left: 4px solid #22c55e !important;
        border-radius: 8px !important;
    }
    
    .stWarning {
        background-color: rgba(234, 179, 8, 0.1) !important;
        border-left: 4px solid #eab308 !important;
        border-radius: 8px !important;
    }
    
    .stError {
        background-color: rgba(239, 68, 68, 0.1) !important;
        border-left: 4px solid #ef4444 !important;
        border-radius: 8px !important;
    }
    
    .stInfo {
        background-color: rgba(59, 130, 246, 0.1) !important;
        border-left: 4px solid #3b82f6 !important;
        border-radius: 8px !important;
    }
    
    /* Answer card */
    .answer-card {
        background: rgba(34, 197, 94, 0.05);
        border: 1px solid rgba(34, 197, 94, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1.5rem;
    }
    
    .answer-heading {
        color: #22c55e;
        font-weight: 700;
        margin-bottom: 0.75rem;
        font-size: 1.1rem;
    }
    
    .answer-text {
        color: rgba(255, 255, 255, 0.9);
        line-height: 1.7;
        font-size: 0.95rem;
    }
    
    /* Metrics */
    .metric-card {
        background: rgba(100, 200, 255, 0.05);
        border: 1px solid rgba(100, 200, 255, 0.2);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #64c8ff 0%, #8a2be2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: rgba(255, 255, 255, 0.6);
        margin-top: 0.5rem;
    }
    
    /* Sidebar */
    .sidebar-section {
        margin-bottom: 1rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid rgba(100, 200, 255, 0.2);
    }
    
    .sidebar-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #64c8ff;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    
    .sidebar-text {
        font-size: 0.8rem;
        color: rgba(255, 255, 255, 0.7);
        line-height: 1.4;
    }
    
    /* Empty states */
    .empty-state {
        text-align: center;
        padding: 3rem 2rem;
        background: rgba(100, 200, 255, 0.03);
        border: 1px dashed rgba(100, 200, 255, 0.2);
        border-radius: 12px;
        color: rgba(255, 255, 255, 0.5);
    }
    
    .empty-state-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
        opacity: 0.5;
    }
    
    .empty-state-text {
        font-size: 1rem;
        margin-bottom: 0.5rem;
    }
    
    .empty-state-subtext {
        font-size: 0.85rem;
        color: rgba(255, 255, 255, 0.4);
    }
    
    /* Text colors */
    .text-primary {
        color: #64c8ff;
    }
    
    .text-success {
        color: #22c55e;
    }
    
    .text-muted {
        color: rgba(255, 255, 255, 0.5);
    }
    
    /* Spinner adjustments */
    .stSpinner > div {
        border-color: rgba(100, 200, 255, 0.3) !important;
        border-right-color: #64c8ff !important;
    }
    
    /* Divider */
    .stDivider {
        border-color: rgba(100, 200, 255, 0.2) !important;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

load_custom_css()

# ==================== SESSION STATE INITIALIZATION ====================
def initialize_session_state():
    """Initialize session state variables."""
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "app" not in st.session_state:
        st.session_state.app = None
    if "uploaded_file_count" not in st.session_state:
        st.session_state.uploaded_file_count = 0
    if "url_count" not in st.session_state:
        st.session_state.url_count = 0

initialize_session_state()

# ==================== SIDEBAR ====================
def render_sidebar():
    """Render professional sidebar with app information."""
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 0.75rem 0; margin-bottom: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.25rem;">🧠</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #fff;">RAG Assistant</div>
            <div style="font-size: 0.75rem; color: rgba(255, 255, 255, 0.5); margin-top: 0.15rem;">
                Multi-Document Retrieval
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # About Section
        st.markdown("""
        <div class="sidebar-section">
            <div class="sidebar-title">📋 About</div>
            <div class="sidebar-text">
            Upload documents and websites to build a smart knowledge base, then ask questions using AI.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Supported Formats
        st.markdown("""
        <div class="sidebar-section">
            <div class="sidebar-title">📁 Formats</div>
            <div class="sidebar-text">
            • PDF • TXT • CSV<br>• Websites & URLs
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Status Section
        if st.session_state.app is not None:
            st.markdown("""
            <div class="sidebar-section">
                <div class="sidebar-title">✅ Status</div>
                <div class="sidebar-text">
                <span style="color: #22c55e;">●</span> Knowledge Base Ready
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="sidebar-section">
                <div class="sidebar-title">⏳ Status</div>
                <div class="sidebar-text">
                <span style="color: #eab308;">●</span> Awaiting Documents
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Quick Stats
        if st.session_state.uploaded_file_count > 0 or st.session_state.url_count > 0:
            st.markdown("""
            <div class="sidebar-section">
                <div class="sidebar-title">📊 Stats</div>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="metric-card" style="padding: 0.75rem;">
                    <div class="metric-value" style="font-size: 1.5rem;">{st.session_state.uploaded_file_count}</div>
                    <div class="metric-label" style="font-size: 0.75rem;">Files</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="metric-card" style="padding: 0.75rem;">
                    <div class="metric-value" style="font-size: 1.5rem;">{st.session_state.url_count}</div>
                    <div class="metric-label" style="font-size: 0.75rem;">URLs</div>
                </div>
                """, unsafe_allow_html=True)

render_sidebar()

# ==================== HERO SECTION ====================
def render_hero():
    """Render the hero section with app title and description."""
    st.markdown("""
    <div class="hero-section">
        <div class="hero-title">Multi-Document RAG Assistant</div>
        <div class="hero-subtitle">Intelligent Document Analysis & Retrieval</div>
        <div class="hero-description">
            Upload documents and websites to build a comprehensive knowledge base. 
            Ask intelligent questions and get AI-powered answers grounded in your data.
        </div>
    </div>
    """, unsafe_allow_html=True)

render_hero()

# ==================== WORKFLOW STEPS ====================
def render_workflow_steps():
    """Render visual workflow steps."""
    st.markdown("""
    <div class="workflow-container">
        <div class="workflow-step">
            <div class="workflow-step-number">1️⃣</div>
            <div class="workflow-step-title">Upload Documents</div>
        </div>
        <div style="display: flex; align-items: center; color: rgba(255, 255, 255, 0.3);">→</div>
        <div class="workflow-step">
            <div class="workflow-step-number">2️⃣</div>
            <div class="workflow-step-title">Build Knowledge Base</div>
        </div>
        <div style="display: flex; align-items: center; color: rgba(255, 255, 255, 0.3);">→</div>
        <div class="workflow-step">
            <div class="workflow-step-number">3️⃣</div>
            <div class="workflow-step-title">Ask Questions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

render_workflow_steps()

# ==================== KNOWLEDGE BASE SECTION ====================
def render_knowledge_base_section():
    """Render the knowledge base upload section."""
    st.markdown("""
    <div class="section-header">
        <span class="section-header-icon">📚</span>
        Build Your Knowledge Base
    </div>
    """, unsafe_allow_html=True)
    
    with st.container(border=False):
        st.markdown("""
        <div style="color: rgba(255, 255, 255, 0.6); margin-bottom: 1rem; font-size: 0.9rem;">
        📤 Upload PDFs, TXT files, CSV files, or websites to create a searchable knowledge base.
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div style="color: #64c8ff; font-weight: 600; margin-bottom: 0.5rem; font-size: 0.9rem;">
            📄 Upload Files
            </div>
            """, unsafe_allow_html=True)
            uploaded_files = st.file_uploader(
                "Choose files",
                accept_multiple_files=True,
                type=["pdf", "txt", "csv"],
                key="file_uploader",
                label_visibility="collapsed"
            )
        
        with col2:
            st.markdown("""
            <div style="color: #64c8ff; font-weight: 600; margin-bottom: 0.5rem; font-size: 0.9rem;">
            🔗 Add URLs
            </div>
            """, unsafe_allow_html=True)
            urls = st.text_area(
                "Enter URLs (one per line):",
                placeholder="https://example.com/article1\nhttps://example.com/article2\nhttps://example.com/article3",
                height=100,
                key="url_input",
                label_visibility="collapsed"
            )
        
        st.divider()
        
        col_left, col_middle, col_right = st.columns([1, 1, 1])
        with col_middle:
            build_kb_button = st.button(
                "🚀 Build Knowledge Base",
                use_container_width=True,
                type="primary",
                key="build_kb_btn"
            )
        
        if build_kb_button:
            if not uploaded_files and not urls:
                st.warning("⚠️ Please upload at least one file or enter at least one URL to build the knowledge base.")
            else:
                try:
                    with st.spinner("🔄 Building your knowledge base... This may take a moment."):
                        st.session_state["retriever"] = build_vectorstore(uploaded_files, urls)
                        st.session_state["app"] = build_app(st.session_state["retriever"])
                        
                        # Update counts
                        st.session_state.uploaded_file_count = len(uploaded_files) if uploaded_files else 0
                        st.session_state.url_count = len([u.strip() for u in urls.split("\n") if u.strip()]) if urls else 0
                        
                    st.success("✅ Knowledge base built successfully!")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error building knowledge base: {str(e)}")

render_knowledge_base_section()

st.divider()

# ==================== QUESTION SECTION ====================
def render_question_section():
    """Render the question asking section."""
    st.markdown("""
    <div class="section-header">
        <span class="section-header-icon">❓</span>
        Ask Your Questions
    </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.app is None:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">🔐</div>
            <div class="empty-state-text">Knowledge Base Not Ready</div>
            <div class="empty-state-subtext">Build your knowledge base first by uploading files or URLs above.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="color: rgba(255, 255, 255, 0.6); margin-bottom: 1rem; font-size: 0.9rem;">
        💡 Ask any question about your documents. Our AI will search through your knowledge base and provide accurate answers.
        </div>
        """, unsafe_allow_html=True)
        
        question = st.text_input(
            "Your question:",
            placeholder="What is... / How do I... / Explain...",
            key="question_input",
            label_visibility="collapsed"
        )
        
        col_left, col_middle, col_right = st.columns([1, 1, 1])
        with col_middle:
            ask_button = st.button(
                "✨ Get Answer",
                use_container_width=True,
                type="primary",
                key="ask_btn"
            )
        
        if ask_button:
            if not question.strip():
                st.warning("⚠️ Please enter a question to get an answer.")
            else:
                try:
                    with st.spinner("🔍 Searching your knowledge base... Generating answer..."):
                        answer = ask_question(question, st.session_state["app"])
                    
                    st.markdown("**✅ Answer:**")
                    st.markdown(answer)
                    
                except Exception as e:
                    st.error(f"❌ Error generating answer: {str(e)}")

render_question_section()

st.divider()

# ==================== FOOTER ====================
st.markdown("""
<div style="text-align: center; padding: 2rem 1rem; color: rgba(255, 255, 255, 0.4); font-size: 0.85rem; margin-top: 2rem;">
    <div>🚀 Multi-Document RAG Assistant</div>
    <div style="margin-top: 0.5rem;">Powered by LangChain, LangGraph, and OpenAI</div>
    <div style="margin-top: 1rem; font-size: 0.8rem;">
        <span style="opacity: 0.5;">Built with Streamlit | Advanced RAG Architecture</span>
    </div>
</div>
""", unsafe_allow_html=True)
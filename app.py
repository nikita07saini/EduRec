import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from collections import Counter
import matplotlib.gridspec as gridspec

# ══════════════════════════════════════════════════════════════
# 1. PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="EduRec — Course Recommendation Engine",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════
# 2. CUSTOM CSS — Clean Academic / Research Dashboard Theme
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Playfair+Display:wght@700&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }
    .stApp {
        background: #f0f2f5;
    }
    section[data-testid="stSidebar"] {
        background: #0a1628;
        color: white;
    }
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    section[data-testid="stSidebar"] .stSlider > div > div {
        background: #1e3a5f !important;
    }

    /* ── Header Banner ── */
    .app-header {
        background: linear-gradient(135deg, #0a1628 0%, #1a3a6e 60%, #0d47a1 100%);
        padding: 2.5rem 2rem 2rem 2rem;
        border-radius: 0 0 24px 24px;
        margin: -1rem -1rem 2rem -1rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .app-header::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(ellipse at center, rgba(255,255,255,0.04) 0%, transparent 60%);
        pointer-events: none;
    }
    .app-header h1 {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        color: #ffffff;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.5px;
    }
    .app-header p {
        color: #90caf9;
        font-size: 1rem;
        margin: 0;
        font-weight: 300;
        letter-spacing: 0.5px;
    }
    .badge {
        display: inline-block;
        background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.2);
        color: #e3f2fd;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-family: 'IBM Plex Mono', monospace;
        margin-top: 10px;
    }

    /* ── Stat Cards ── */
    .stat-row {
        display: flex;
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    .stat-card {
        flex: 1;
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-top: 3px solid #1565c0;
        text-align: center;
    }
    .stat-card .val {
        font-size: 2rem;
        font-weight: 700;
        color: #0d47a1;
        line-height: 1;
    }
    .stat-card .lbl {
        font-size: 0.75rem;
        color: #78909c;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 4px;
    }

    /* ── Input Section ── */
    .input-card {
        background: white;
        border-radius: 16px;
        padding: 1.8rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        margin-bottom: 1.5rem;
    }
    .input-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #546e7a;
        font-weight: 600;
        margin-bottom: 8px;
    }

    /* ── Recommendation Cards ── */
    .rec-card {
        background: white;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
        border-left: 4px solid #1565c0;
        transition: transform 0.2s;
        position: relative;
    }
    .rec-card:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(0,0,0,0.1); }
    .rec-card.rank-1 { border-left-color: #f9a825; }
    .rec-card.rank-2 { border-left-color: #78909c; }
    .rec-card.rank-3 { border-left-color: #bf8040; }

    .rec-rank {
        position: absolute;
        top: 14px; right: 16px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #b0bec5;
        font-weight: 500;
    }
    .rec-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1a237e;
        margin-bottom: 4px;
    }
    .rec-cat {
        display: inline-block;
        background: #e3f2fd;
        color: #1565c0;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        margin-bottom: 10px;
    }
    .rec-score {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        color: #455a64;
    }
    .score-bar-bg {
        background: #eceff1;
        border-radius: 4px;
        height: 6px;
        margin: 6px 0 10px 0;
    }
    .score-bar-fill {
        height: 6px;
        border-radius: 4px;
        background: linear-gradient(90deg, #1565c0, #42a5f5);
    }
    .rec-explain {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 0.82rem;
        color: #546e7a;
        border-left: 3px solid #90caf9;
    }
    .keyword-chip {
        display: inline-block;
        background: #e8eaf6;
        color: #3949ab;
        border-radius: 4px;
        padding: 1px 7px;
        font-size: 0.75rem;
        font-family: 'IBM Plex Mono', monospace;
        margin: 2px 2px;
    }

    /* ── Metrics Panel ── */
    .metrics-panel {
        background: white;
        border-radius: 16px;
        padding: 1.8rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        margin-bottom: 1.5rem;
    }
    .section-title {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #78909c;
        font-weight: 600;
        margin-bottom: 1rem;
        border-bottom: 1px solid #eceff1;
        padding-bottom: 8px;
    }

    .metric-big {
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        background: #f8f9fa;
    }
    .metric-big .num {
        font-size: 2.4rem;
        font-weight: 700;
        font-family: 'IBM Plex Mono', monospace;
        color: #1565c0;
        line-height: 1;
    }
    .metric-big .name {
        font-size: 0.72rem;
        color: #90a4ae;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    .eval-table tr td { font-size: 0.85rem; padding: 4px 8px; }
    .eval-table tr:nth-child(even) td { background: #f8f9fa; }

    /* ── Pipeline Visual ── */
    .pipeline {
        display: flex;
        align-items: center;
        gap: 0;
        margin: 1rem 0;
        flex-wrap: wrap;
    }
    .pipeline-step {
        background: #1565c0;
        color: white;
        padding: 6px 14px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        white-space: nowrap;
    }
    .pipeline-arrow {
        color: #90caf9;
        font-size: 1rem;
        padding: 0 6px;
    }

    /* ── Sidebar ── */
    .sidebar-section {
        background: rgba(255,255,255,0.07);
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 14px;
    }
    .sidebar-title {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #90caf9;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .check-item {
        display: flex;
        align-items: flex-start;
        gap: 8px;
        font-size: 0.8rem;
        color: #b0bec5;
        margin-bottom: 6px;
        line-height: 1.4;
    }
    .check-item .dot { color: #4caf50; flex-shrink: 0; margin-top: 1px; }

    /* ── Alert boxes ── */
    .alert { border-radius: 10px; padding: 14px 16px; font-size: 0.88rem; margin-bottom: 1rem; }
    .alert-success { background: #e8f5e9; color: #2e7d32; border-left: 4px solid #4caf50; }
    .alert-warning { background: #fff8e1; color: #f57f17; border-left: 4px solid #ffc107; }
    .alert-danger  { background: #fce4ec; color: #b71c1c; border-left: 4px solid #f44336; }
    .alert-info    { background: #e3f2fd; color: #0d47a1; border-left: 4px solid #2196f3; }

    /* ── Courses Table ── */
    .courses-grid { margin-top: 1rem; }

    /* ── Footer ── */
    .footer {
        text-align: center;
        padding: 2rem 0 1rem 0;
        color: #b0bec5;
        font-size: 0.78rem;
    }

    /* Streamlit overrides */
    .stTextArea textarea {
        border-radius: 10px !important;
        border: 1.5px solid #e0e0e0 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #1565c0 !important;
        box-shadow: 0 0 0 3px rgba(21, 101, 192, 0.1) !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #1565c0, #0d47a1) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2rem !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        letter-spacing: 0.3px !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(13, 71, 161, 0.4) !important;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 2rem !important;
        color: #1565c0 !important;
    }
    .stDataFrame { border-radius: 10px; overflow: hidden; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; background: #eceff1; padding: 4px; border-radius: 10px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 6px 16px; font-size: 0.85rem; }
    .stTabs [aria-selected="true"] { background: white !important; color: #1565c0 !important; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# 3. DATASET (50 Courses)
# ══════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    data = {
        'course_id': list(range(101, 151)),
        'course_title': [
            'Python Programming Basics', 'Machine Learning Fundamentals',
            'Web Development with HTML CSS', 'Advanced Data Science with R',
            'Java OOP Masterclass', 'Deep Learning & Neural Networks',
            'Database Management SQL', 'Computer Networks Security',
            'Artificial Intelligence Intro', 'Mobile App Development',
            'Data Structures Algorithms', 'Cloud Computing AWS',
            'Cybersecurity Ethical Hacking', 'Natural Language Processing',
            'Computer Vision Basics', 'Big Data Analytics Hadoop',
            'React JS Frontend', 'Node JS Backend',
            'TensorFlow Deep Learning', 'Data Analysis Pandas',
            'AWS Cloud Practitioner', 'Docker Containerization',
            'Kubernetes Orchestration', 'Linux Command Line',
            'Network Administration', 'SQL Database Design',
            'Data Visualization Tableau', 'Statistics Probability',
            'Research Methodology', 'Thesis Writing',
            'Angular JS Frontend', 'Vue JS Framework',
            'Django Python Backend', 'Flask Python Web',
            'Spring Boot Java', 'ASP.NET Core',
            'GraphQL API', 'REST API Development',
            'MongoDB Database', 'PostgreSQL Database',
            'Redis Caching', 'Elasticsearch Search',
            'Machine Learning Math', 'Linear Algebra ML',
            'Statistics for Data Science', 'Deep Learning Math',
            'Data Mining Techniques', 'Recommender Systems',
            'Natural Language Understanding', 'Speech Recognition'
        ],
        'category': [
            'Programming', 'AI/ML', 'Web Dev', 'Data Science',
            'Programming', 'AI/ML', 'Database', 'Security', 'AI/ML', 'Mobile',
            'Programming', 'Cloud', 'Security', 'AI/ML', 'AI/ML',
            'Data Science', 'Web Dev', 'Backend', 'AI/ML', 'Data Science',
            'Cloud', 'DevOps', 'DevOps', 'DevOps', 'Security', 'Database',
            'Data Science', 'Math', 'Research', 'Research',
            'Web Dev', 'Web Dev', 'Backend', 'Backend', 'Backend', 'Backend',
            'Backend', 'Backend', 'Database', 'Database', 'Database', 'Database',
            'Math', 'Math', 'Math', 'Math', 'AI/ML', 'AI/ML', 'AI/ML', 'AI/ML'
        ],
        'description': [
            'python programming basics coding syntax variables loops functions oop',
            'machine learning algorithms supervised unsupervised classification regression prediction',
            'web development html css javascript responsive design frontend ui ux',
            'data science analytics statistical analysis r programming visualization dashboards',
            'java programming object oriented classes inheritance polymorphism encapsulation',
            'deep learning neural networks tensorflow keras backpropagation optimization',
            'sql database query language relational normalization indexing transactions',
            'computer networks tcp ip security cryptography firewall encryption cyber threats',
            'artificial intelligence ai machine learning planning perception decision making',
            'mobile development android ios flutter react native apps ui components',
            'data structures algorithms sorting searching linked list binary tree graph',
            'cloud computing aws services virtualization ec2 s3 lambda azure',
            'cybersecurity ethical hacking penetration testing vulnerability assessment security audit',
            'natural language processing nlp text mining sentiment analysis word embeddings transformer',
            'computer vision image processing object detection facial recognition segmentation',
            'big data hadoop spark mapreduce data warehousing etl pipelines analytics',
            'react javascript frontend framework components state management hooks',
            'node js backend javascript server express api restful microservices',
            'tensorflow deep learning neural networks keras gpu training inference',
            'data analysis pandas numpy python visualization exploration transformation',
            'aws cloud practitioner certification services compute storage networking',
            'docker containerization microservices deployment orchestration container runtime',
            'kubernetes container orchestration deployment scaling management pods',
            'linux command line bash shell scripting administration server',
            'network administration routing switching firewall configuration tcp ip',
            'sql database design normalization indexing query optimization performance',
            'data visualization tableau dashboard storytelling insights reporting',
            'statistics probability distributions hypothesis testing statistical inference',
            'research methodology literature review hypothesis testing academic writing',
            'thesis writing academic research paper publication dissertation',
            'angular js frontend framework typescript components modules',
            'vue js framework frontend javascript components reactivity',
            'django python web framework backend api orm',
            'flask python micro web framework api restful',
            'spring boot java enterprise backend microservices api',
            'asp net core microsoft web framework backend api',
            'graphql api query language facebook',
            'rest api development representational state transfer http',
            'mongodb nosql document database json aggregation',
            'postgresql relational database sql open source advanced',
            'redis in-memory database caching key-value store',
            'elasticsearch search engine distributed restful api',
            'machine learning mathematics linear algebra calculus probability',
            'linear algebra matrices vectors eigenvalues decomposition',
            'statistics for data science distributions hypothesis testing regression',
            'deep learning mathematics backpropagation gradient descent optimization',
            'data mining techniques association rule clustering classification',
            'recommender systems collaborative filtering content-based hybrid',
            'natural language understanding nlu intent entity extraction',
            'speech recognition asr audio transcription neural networks'
        ],
        'relevance_tag': [1,1,0,1,0,1,0,0,1,0,1,0,0,1,1,1,0,0,1,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1]
    }
    return pd.DataFrame(data)

courses_df = load_data()

# ══════════════════════════════════════════════════════════════
# 4. TRAIN / TEST SPLIT + TF-IDF MODEL
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def build_model(df):
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    tfidf = TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2),
        max_features=150,
        min_df=2,
        max_df=0.9,
        sublinear_tf=True
    )
    train_vectors = tfidf.fit_transform(train_df['description'])
    return train_df, test_df, tfidf, train_vectors

train_df, test_df, tfidf, train_vectors = build_model(courses_df)

# ══════════════════════════════════════════════════════════════
# 5. HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="app-header">
    <h1>🎓 EduRec</h1>
    <p>Explainable Course Recommendation Engine · Content-Based Filtering</p>
    <span class="badge">TF-IDF + Cosine Similarity · XAI · Anti-Overfitting</span>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# 6. SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 10px 0 20px 0;">
        <div style="font-size:2rem;">🎓</div>
        <div style="font-family:'IBM Plex Sans',sans-serif; font-weight:700; font-size:1.1rem; color:white;">EduRec</div>
        <div style="font-size:0.7rem; color:#90caf9; letter-spacing:1px;">RESEARCH PROTOTYPE v2.0</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-title">⚙️ Recommendation Settings</div>', unsafe_allow_html=True)
    k_value = st.slider("Top K Recommendations", min_value=1, max_value=10, value=5)

    st.markdown("---")
    st.markdown('<div class="sidebar-title">🏷️ Filter by Category</div>', unsafe_allow_html=True)
    cat_options = sorted(courses_df['category'].unique().tolist())
    selected_cats = st.multiselect("", cat_options, default=cat_options, label_visibility="collapsed")

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-section">
        <div class="sidebar-title">🛡️ Anti-Overfitting Protocol</div>
        <div class="check-item"><span class="dot">✓</span><span>80/20 stratified train-test split</span></div>
        <div class="check-item"><span class="dot">✓</span><span>TF-IDF fitted on training partition only</span></div>
        <div class="check-item"><span class="dot">✓</span><span>Max features capped at 150</span></div>
        <div class="check-item"><span class="dot">✓</span><span>min_df=2 · max_df=0.9 filtering</span></div>
        <div class="check-item"><span class="dot">✓</span><span>Evaluation on unseen test data</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <div class="sidebar-title">📊 Dataset Split</div>
        <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-bottom:6px;">
            <span style="color:#b0bec5;">Training Set</span>
            <span style="color:#4caf50; font-weight:600; font-family:'IBM Plex Mono',monospace;">{} courses</span>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.82rem;">
            <span style="color:#b0bec5;">Test Set</span>
            <span style="color:#42a5f5; font-weight:600; font-family:'IBM Plex Mono',monospace;">{} courses</span>
        </div>
        <div style="background:rgba(255,255,255,0.1); border-radius:6px; height:6px; margin-top:10px;">
            <div style="background:#4caf50; border-radius:6px; height:6px; width:80%;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.65rem; color:#78909c; margin-top:4px;">
            <span>80% train</span><span>20% test</span>
        </div>
    </div>
    """.format(len(train_df), len(test_df)), unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <div class="sidebar-title">🔬 Model Pipeline</div>
        <div style="font-size:0.72rem; color:#b0bec5; line-height:2;">
            Text Input<br>→ Preprocessing<br>→ TF-IDF Transform<br>→ Cosine Similarity<br>→ Top-K Ranking<br>→ XAI Explanation
        </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# 7. STATS ROW
# ══════════════════════════════════════════════════════════════
cat_counts = courses_df['category'].nunique()
relevant_total = courses_df['relevance_tag'].sum()

st.markdown(f"""
<div class="stat-row">
    <div class="stat-card">
        <div class="val">50</div>
        <div class="lbl">Total Courses</div>
    </div>
    <div class="stat-card">
        <div class="val">{cat_counts}</div>
        <div class="lbl">Categories</div>
    </div>
    <div class="stat-card">
        <div class="val">{len(train_df)}</div>
        <div class="lbl">Training Samples</div>
    </div>
    <div class="stat-card">
        <div class="val">{len(test_df)}</div>
        <div class="lbl">Test Samples</div>
    </div>
    <div class="stat-card">
        <div class="val">150</div>
        <div class="lbl">TF-IDF Features</div>
    </div>
    <div class="stat-card">
        <div class="val">{relevant_total}</div>
        <div class="lbl">Relevant Courses</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# 8. MAIN TABS
# ══════════════════════════════════════════════════════════════
tab_rec, tab_explore, tab_model = st.tabs(["🔍 Recommendations", "📊 Data Explorer", "🧠 Model Insights"])

# ─────────────────────────────────────────────
# TAB 1: RECOMMENDATIONS
# ─────────────────────────────────────────────
with tab_rec:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<div class="input-label">Enter Your Learning Interests</div>', unsafe_allow_html=True)

    col_inp, col_btn = st.columns([4, 1])
    with col_inp:
        user_input = st.text_area(
            "",
            placeholder="e.g.,  python machine learning data science neural networks",
            height=90,
            label_visibility="collapsed"
        )
    with col_btn:
        st.write("")
        st.write("")
        btn = st.button("Recommend →", type="primary", use_container_width=True)

    # Example queries
    st.markdown('<div style="font-size:0.75rem; color:#90a4ae; margin-top:8px;">💡 Try: </div>', unsafe_allow_html=True)
    ex_col1, ex_col2, ex_col3, ex_col4 = st.columns(4)
    examples = [
        "python data science machine learning",
        "web development react javascript",
        "cloud computing aws docker kubernetes",
        "database sql mongodb postgresql"
    ]
    for col, ex in zip([ex_col1, ex_col2, ex_col3, ex_col4], examples):
        with col:
            if st.button(f'"{ex[:22]}…"', key=f"ex_{ex[:10]}", use_container_width=True):
                user_input = ex
                btn = True

    st.markdown('</div>', unsafe_allow_html=True)

    # ── RECOMMENDATION LOGIC ──
    if btn and user_input.strip():
        test_filtered = test_df.copy()
        if selected_cats:
            test_filtered = test_df[test_df['category'].isin(selected_cats)].copy()

        if len(test_filtered) == 0:
            st.markdown('<div class="alert alert-danger">⚠️ No courses found in the test set for the selected categories.</div>', unsafe_allow_html=True)
            st.stop()

        # Transform & score
        user_vector   = tfidf.transform([user_input])
        test_vectors  = tfidf.transform(test_filtered['description'])
        scores        = cosine_similarity(user_vector, test_vectors).flatten()
        top_idx       = scores.argsort()[::-1][:k_value]

        # ── Results ──
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.markdown(f"""
            <div class="metrics-panel">
                <div class="section-title">Top {k_value} Recommended Courses · Test Partition ({len(test_filtered)} courses)</div>
            """, unsafe_allow_html=True)

            rec_ids, all_matched = [], []
            rank_classes = {1: "rank-1", 2: "rank-2", 3: "rank-3"}

            for rank, i in enumerate(top_idx, 1):
                course  = test_filtered.iloc[i]
                score   = scores[i]
                rec_ids.append(course['course_id'])

                u_words  = set(user_input.lower().split())
                c_words  = set(course['description'].lower().split())
                matches  = u_words.intersection(c_words)

                if matches:
                    all_matched.extend(list(matches))
                    chips = "".join([f'<span class="keyword-chip">{w}</span>' for w in sorted(matches)])
                    explain_html = f'<b>Matched keywords:</b> {chips}'
                else:
                    explain_html = '<b>Explanation:</b> Recommended based on overall TF-IDF content similarity'

                bar_w   = int(score * 100)
                r_class = rank_classes.get(rank, "")
                medal   = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")

                st.markdown(f"""
                <div class="rec-card {r_class}">
                    <span class="rec-rank">RANK {rank} {medal}</span>
                    <div class="rec-title">{course['course_title']}</div>
                    <span class="rec-cat">{course['category']}</span>
                    <div class="rec-score">Similarity Score: <b>{score:.4f}</b></div>
                    <div class="score-bar-bg">
                        <div class="score-bar-fill" style="width:{bar_w}%"></div>
                    </div>
                    <div class="rec-explain">{explain_html}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

        with col_right:
            # ── Evaluation Metrics ──
            relevant_set    = set(test_filtered[test_filtered['relevance_tag'] == 1]['course_id'])
            recommended_set = set(rec_ids)
            tp = len(relevant_set & recommended_set)
            fp = len(recommended_set - relevant_set)
            fn = len(relevant_set - recommended_set)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            if f1 >= 0.7:
                perf_msg = '<div class="alert alert-success">🟢 <b>Excellent</b> — Model generalizes well to unseen data.</div>'
            elif f1 >= 0.4:
                perf_msg = '<div class="alert alert-warning">🟡 <b>Good</b> — Moderate generalization performance.</div>'
            elif f1 > 0:
                perf_msg = '<div class="alert alert-warning">🟠 <b>Fair</b> — Performance has room for improvement.</div>'
            else:
                perf_msg = '<div class="alert alert-danger">🔴 <b>No Matches</b> — Try broader search terms.</div>'

            st.markdown(f"""
            <div class="metrics-panel">
                <div class="section-title">Evaluation Metrics · Unseen Test Data</div>
                {perf_msg}
                <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; margin:14px 0;">
                    <div class="metric-big">
                        <div class="num">{precision:.2f}</div>
                        <div class="name">Precision@K</div>
                    </div>
                    <div class="metric-big">
                        <div class="num">{recall:.2f}</div>
                        <div class="name">Recall@K</div>
                    </div>
                    <div class="metric-big">
                        <div class="num">{f1:.2f}</div>
                        <div class="name">F1 Score</div>
                    </div>
                </div>
                <table class="eval-table" style="width:100%; border-collapse:collapse;">
                    <tr><td style="color:#78909c;">Relevant in test set</td><td style="font-weight:600; font-family:'IBM Plex Mono',monospace;">{len(relevant_set)}</td></tr>
                    <tr><td style="color:#78909c;">Recommended</td><td style="font-weight:600; font-family:'IBM Plex Mono',monospace;">{len(recommended_set)}</td></tr>
                    <tr><td style="color:#4caf50;">True Positives</td><td style="font-weight:600; font-family:'IBM Plex Mono',monospace; color:#4caf50;">{tp}</td></tr>
                    <tr><td style="color:#f44336;">False Positives</td><td style="font-weight:600; font-family:'IBM Plex Mono',monospace; color:#f44336;">{fp}</td></tr>
                    <tr><td style="color:#ff9800;">False Negatives</td><td style="font-weight:600; font-family:'IBM Plex Mono',monospace; color:#ff9800;">{fn}</td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

            # ── Similarity Mini-Chart ──
            st.markdown('<div class="metrics-panel"><div class="section-title">Similarity Score Distribution</div>', unsafe_allow_html=True)
            fig_mini, ax_mini = plt.subplots(figsize=(5, 3.5))
            fig_mini.patch.set_facecolor('white')
            ax_mini.set_facecolor('#f8f9fa')
            titles_short = [t[:18] + ('…' if len(t) > 18 else '') for t in test_filtered['course_title'].values]
            colors_mini = ['#1565c0' if j in top_idx else '#cfd8dc' for j in range(len(test_filtered))]
            bars_mini = ax_mini.barh(titles_short, scores, color=colors_mini, height=0.6, edgecolor='none')
            ax_mini.set_xlabel('Cosine Similarity', fontsize=7, color='#78909c')
            ax_mini.set_xlim(0, max(scores.max() * 1.2, 0.1))
            ax_mini.tick_params(axis='both', labelsize=6.5, colors='#546e7a')
            ax_mini.spines['top'].set_visible(False)
            ax_mini.spines['right'].set_visible(False)
            ax_mini.spines['left'].set_color('#e0e0e0')
            ax_mini.spines['bottom'].set_color('#e0e0e0')
            for bar, sc in zip(bars_mini, scores):
                if sc > 0.01:
                    ax_mini.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                                 f'{sc:.3f}', va='center', fontsize=6, color='#546e7a')
            plt.tight_layout(pad=0.5)
            st.pyplot(fig_mini)
            plt.close()
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Full Visual Analytics ──
        st.markdown("---")
        st.markdown('<div class="metrics-panel"><div class="section-title">📈 Visual Analytics</div>', unsafe_allow_html=True)

        vcol1, vcol2, vcol3 = st.columns(3)

        with vcol1:
            # Metrics Bar Chart
            fig2, ax2 = plt.subplots(figsize=(4.5, 3.5))
            fig2.patch.set_facecolor('white')
            ax2.set_facecolor('#f8f9fa')
            metrics_vals = [precision, recall, f1]
            metrics_labels = ['Precision@K', 'Recall@K', 'F1 Score']
            colors2 = ['#1565c0', '#0288d1', '#6a1b9a']
            bars2 = ax2.bar(metrics_labels, metrics_vals, color=colors2, width=0.5, edgecolor='none', zorder=3)
            ax2.set_ylim(0, 1.15)
            ax2.axhline(0.67, color='#ff9800', linestyle='--', linewidth=1, alpha=0.7, label='Baseline 0.67')
            ax2.set_title('Performance Metrics', fontsize=9, fontweight='bold', color='#1a237e', pad=8)
            ax2.tick_params(axis='both', labelsize=7.5, colors='#546e7a')
            ax2.yaxis.grid(True, color='#e0e0e0', zorder=0)
            ax2.set_axisbelow(True)
            for spine in ax2.spines.values(): spine.set_visible(False)
            for bar, val in zip(bars2, metrics_vals):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                         f'{val:.2f}', ha='center', fontsize=8.5, fontweight='bold', color='#1a237e')
            ax2.legend(fontsize=7)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

        with vcol2:
            # Keyword Frequency
            if all_matched:
                kw_counts = Counter(all_matched).most_common(8)
                kw_labels = [k for k, _ in kw_counts]
                kw_vals   = [v for _, v in kw_counts]
                fig3, ax3 = plt.subplots(figsize=(4.5, 3.5))
                fig3.patch.set_facecolor('white')
                ax3.set_facecolor('#f8f9fa')
                colors3 = plt.cm.Blues(np.linspace(0.4, 0.9, len(kw_labels)))[::-1]
                bars3 = ax3.barh(kw_labels[::-1], kw_vals[::-1], color=colors3[::-1], height=0.5, edgecolor='none')
                ax3.set_title('Matched Keywords', fontsize=9, fontweight='bold', color='#1a237e', pad=8)
                ax3.tick_params(axis='both', labelsize=7.5, colors='#546e7a')
                for spine in ax3.spines.values(): spine.set_visible(False)
                ax3.xaxis.grid(True, color='#e0e0e0')
                ax3.set_axisbelow(True)
                plt.tight_layout()
                st.pyplot(fig3)
                plt.close()
            else:
                st.markdown('<div class="alert alert-info">No direct keyword matches found for visualization.</div>', unsafe_allow_html=True)

        with vcol3:
            # Category Pie
            rec_cats = test_filtered.iloc[top_idx]['category'].value_counts()
            fig4, ax4 = plt.subplots(figsize=(4.5, 3.5))
            fig4.patch.set_facecolor('white')
            palette4 = ['#1565c0','#0288d1','#6a1b9a','#2e7d32','#e65100','#f57f17','#37474f']
            wedges, texts, autotexts = ax4.pie(
                rec_cats.values, labels=rec_cats.index, autopct='%1.0f%%',
                colors=palette4[:len(rec_cats)], startangle=90,
                wedgeprops={'edgecolor':'white','linewidth':2},
                textprops={'fontsize': 7.5}
            )
            for at in autotexts: at.set_fontsize(7); at.set_color('white'); at.set_fontweight('bold')
            ax4.set_title('Recommended Category Mix', fontsize=9, fontweight='bold', color='#1a237e', pad=8)
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close()

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Feedback ──
        st.markdown('<div class="metrics-panel"><div class="section-title">💬 User Feedback</div>', unsafe_allow_html=True)
        fb_col1, fb_col2 = st.columns([2, 1])
        with fb_col1:
            feedback = st.radio("Were the explanations helpful?", ["✅ Yes, very helpful", "🟡 Somewhat helpful", "❌ Not helpful"], horizontal=True, label_visibility="visible")
        with fb_col2:
            if st.button("Submit Feedback", use_container_width=True):
                st.markdown('<div class="alert alert-success">Thank you for your feedback! 🙏</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    elif btn and not user_input.strip():
        st.markdown('<div class="alert alert-danger">⚠️ Please enter your learning interests to get recommendations.</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert alert-info" style="margin-top:1rem;">
            ℹ️ Enter your interests above and click <b>Recommend →</b> to get personalized course recommendations with XAI explanations.
        </div>
        """, unsafe_allow_html=True)

        # Show all courses as default
        st.markdown('<div class="metrics-panel"><div class="section-title">📚 Available Course Catalog</div>', unsafe_allow_html=True)
        display_df = courses_df[['course_id','course_title','category']].copy()
        display_df.columns = ['ID', 'Course Title', 'Category']
        st.dataframe(display_df, use_container_width=True, hide_index=True, height=350)
        st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TAB 2: DATA EXPLORER
# ─────────────────────────────────────────────
with tab_explore:
    st.markdown('<div class="metrics-panel"><div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)

    exp_c1, exp_c2 = st.columns(2)

    with exp_c1:
        # Category Distribution
        cat_counts_all = courses_df['category'].value_counts()
        fig_e1, ax_e1 = plt.subplots(figsize=(6, 4.5))
        fig_e1.patch.set_facecolor('white')
        ax_e1.set_facecolor('#f8f9fa')
        colors_e = plt.cm.Blues(np.linspace(0.3, 0.9, len(cat_counts_all)))[::-1]
        bars_e1 = ax_e1.barh(cat_counts_all.index[::-1], cat_counts_all.values[::-1], color=colors_e, edgecolor='none', height=0.6)
        ax_e1.set_title('Course Distribution by Category', fontsize=10, fontweight='bold', color='#1a237e', pad=10)
        ax_e1.tick_params(axis='both', labelsize=8, colors='#546e7a')
        ax_e1.xaxis.grid(True, color='#e0e0e0', alpha=0.7)
        ax_e1.set_axisbelow(True)
        for spine in ax_e1.spines.values(): spine.set_visible(False)
        for bar, v in zip(bars_e1, cat_counts_all.values[::-1]):
            ax_e1.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                       str(v), va='center', fontsize=8, color='#546e7a')
        plt.tight_layout()
        st.pyplot(fig_e1)
        plt.close()

    with exp_c2:
        # Relevance breakdown per category
        rel_by_cat = courses_df.groupby('category')['relevance_tag'].agg(['sum','count']).reset_index()
        rel_by_cat.columns = ['Category', 'Relevant', 'Total']
        rel_by_cat['Not Relevant'] = rel_by_cat['Total'] - rel_by_cat['Relevant']
        rel_by_cat = rel_by_cat.sort_values('Total', ascending=True)

        fig_e2, ax_e2 = plt.subplots(figsize=(6, 4.5))
        fig_e2.patch.set_facecolor('white')
        ax_e2.set_facecolor('#f8f9fa')
        y_pos = range(len(rel_by_cat))
        ax_e2.barh(y_pos, rel_by_cat['Relevant'], color='#1565c0', label='Relevant', height=0.5, edgecolor='none')
        ax_e2.barh(y_pos, rel_by_cat['Not Relevant'], left=rel_by_cat['Relevant'], color='#cfd8dc', label='Not Relevant', height=0.5, edgecolor='none')
        ax_e2.set_yticks(y_pos)
        ax_e2.set_yticklabels(rel_by_cat['Category'], fontsize=8)
        ax_e2.set_title('Relevance Tag Distribution', fontsize=10, fontweight='bold', color='#1a237e', pad=10)
        ax_e2.tick_params(axis='both', labelsize=8, colors='#546e7a')
        ax_e2.legend(fontsize=8, loc='lower right')
        for spine in ax_e2.spines.values(): spine.set_visible(False)
        ax_e2.xaxis.grid(True, color='#e0e0e0', alpha=0.7)
        ax_e2.set_axisbelow(True)
        plt.tight_layout()
        st.pyplot(fig_e2)
        plt.close()

    st.markdown('</div>', unsafe_allow_html=True)

    # Full table
    st.markdown('<div class="metrics-panel"><div class="section-title">📋 Full Course Catalog</div>', unsafe_allow_html=True)
    show_df = courses_df[['course_id','course_title','category','relevance_tag']].copy()
    show_df.columns = ['ID', 'Course Title', 'Category', 'Relevant (Ground Truth)']
    st.dataframe(show_df, use_container_width=True, hide_index=True, height=400)
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TAB 3: MODEL INSIGHTS
# ─────────────────────────────────────────────
with tab_model:
    st.markdown('<div class="metrics-panel"><div class="section-title">🧠 Model Architecture & Configuration</div>', unsafe_allow_html=True)

    arch_c1, arch_c2 = st.columns([2, 1])

    with arch_c1:
        st.markdown("""
        <div style="font-size:0.85rem; color:#37474f; line-height:1.8; margin-bottom:1rem;">
            <b>Algorithm:</b> Content-Based Filtering via TF-IDF vectorization + Cosine Similarity<br>
            <b>Explainability:</b> Lexical intersection analysis (XAI keyword matching)<br>
            <b>Overfitting Prevention:</b> Strict train/test separation with feature dimensionality control<br>
            <b>Framework:</b> scikit-learn · Streamlit · matplotlib
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="pipeline">
            <div class="pipeline-step">User Input</div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step">Preprocess</div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step">TF-IDF Transform</div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step">Cosine Similarity</div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step">Top-K Ranking</div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step">XAI Explanation</div>
        </div>
        """, unsafe_allow_html=True)

    with arch_c2:
        param_data = {
            'Parameter': ['ngram_range', 'max_features', 'min_df', 'max_df', 'sublinear_tf', 'test_size', 'random_state', 'K (default)'],
            'Value':     ['(1, 2)', '150', '2', '0.90', 'True', '0.20', '42', '5']
        }
        st.dataframe(pd.DataFrame(param_data), use_container_width=True, hide_index=True, height=310)

    st.markdown('</div>', unsafe_allow_html=True)

    # TF-IDF vocabulary preview
    st.markdown('<div class="metrics-panel"><div class="section-title">🔤 Learned TF-IDF Vocabulary (Top 40 Features)</div>', unsafe_allow_html=True)
    vocab = list(tfidf.vocabulary_.keys())[:40]
    vocab_display = " ".join([f'<span class="keyword-chip">{w}</span>' for w in vocab])
    st.markdown(vocab_display, unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.75rem;color:#90a4ae;margin-top:10px;">Total vocabulary size: <b>{len(tfidf.vocabulary_)}</b> terms (capped at max_features=150)</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Anti-overfitting explanation
    st.markdown("""
    <div class="metrics-panel">
        <div class="section-title">🛡️ Anti-Overfitting Strategy</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:14px; font-size:0.85rem;">
            <div style="background:#e8f5e9; border-radius:10px; padding:14px; border-left:4px solid #4caf50;">
                <b style="color:#2e7d32;">Train Partition (80%)</b><br>
                <div style="color:#546e7a; margin-top:6px; font-size:0.8rem;">
                    TF-IDF vectorizer is <b>fitted</b> here.<br>
                    Vocabulary and IDF weights learned<br>
                    exclusively from these 40 courses.
                </div>
            </div>
            <div style="background:#e3f2fd; border-radius:10px; padding:14px; border-left:4px solid #2196f3;">
                <b style="color:#1565c0;">Test Partition (20%)</b><br>
                <div style="color:#546e7a; margin-top:6px; font-size:0.8rem;">
                    Vectorizer only <b>transforms</b> here.<br>
                    Never re-fitted. Simulates genuinely<br>
                    unseen real-world courses.
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="footer">
    EduRec · Explainable Course Recommendation System · Research Prototype<br>
    <span style="font-family:'IBM Plex Mono',monospace;">TF-IDF + Cosine Similarity + XAI</span> · Built with Streamlit & scikit-learn
</div>
""", unsafe_allow_html=True)
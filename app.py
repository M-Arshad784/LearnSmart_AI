"""LearnSmart AI – Personalized Learning Recommendation System (Streamlit)"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="LearnSmart AI", page_icon="🎓", layout="wide")

# ───────────────────────── Constants ─────────────────────────
SUBJECTS = ["Maths Concept Background", "Programming Background", "Computer Concept Background"]
SHORT = {"Maths Concept Background": "Maths", "Programming Background": "Programming",
         "Computer Concept Background": "Computer"}
SUBJECT_ICON = {"Maths Concept Background": "📐", "Programming Background": "💻",
                "Computer Concept Background": "🖥️"}
LEVELS = ["Beginner", "Intermediate", "Advanced"]
CATEGORIES = ["At Risk", "Average", "Good", "Excellent"]
CAT_COLOR = {"At Risk": "#ef4444", "Average": "#f59e0b", "Good": "#3b82f6", "Excellent": "#10b981"}
CAT_EMOJI = {"At Risk": "⚠️", "Average": "📘", "Good": "👍", "Excellent": "🏆"}
TYPE_ICON = {"Video": "🎬", "Practice": "✏️", "Quiz": "🧠", "Article": "📖"}
STATUS_COLOR = {"Weak": "#ef4444", "Moderate": "#f59e0b", "Strong": "#10b981"}
FEATURES = [
    "study_hours", "attendance", "sleep_hours", "previous_score", "quiz_marks",
    "presentation_marks", "project_marks", "midterm_marks", "final_term_marks",
    "Maths Concept Background", "Programming Background", "Computer Concept Background",
]

# ───────────────────────── Styling ─────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px;}
html, body, [class*="css"], .stApp {font-family: 'Inter', 'Segoe UI', sans-serif;}
.stApp {background: #f5f6fa;}

/* ── Header ── */
.topbar {
  display:flex; align-items:center; justify-content:space-between; gap:20px; flex-wrap:wrap;
  background: linear-gradient(115deg, #0f172a 0%, #1e1b4b 55%, #3730a3 100%);
  border-radius: 20px; padding: 28px 34px; margin-bottom: 26px;
  box-shadow: 0 20px 40px -22px rgba(15,23,42,.8);
}
.brand {display:flex; align-items:center; gap:16px;}
.logo {width:52px; height:52px; border-radius:14px; background:linear-gradient(135deg,#818cf8,#c084fc);
       display:flex; align-items:center; justify-content:center; font-size:1.6rem;}
.brand h1 {margin:0; color:#fff; font-size:1.75rem; font-weight:800; letter-spacing:-.4px; line-height:1.1;}
.brand p  {margin:3px 0 0; color:#c7d2fe; font-size:.95rem;}
.chips {display:flex; gap:10px; flex-wrap:wrap;}
.chip {background:rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.18); color:#e0e7ff;
       padding:7px 14px; border-radius:999px; font-size:.8rem; font-weight:600;}

/* ── Form sections ── */
.sec {display:flex; align-items:center; gap:12px; margin-bottom:6px;}
.sec .n {width:30px; height:30px; border-radius:9px; background:#eef2ff; color:#4f46e5;
         font-weight:800; font-size:.85rem; display:flex; align-items:center; justify-content:center;}
.sec .h {font-weight:700; font-size:1.02rem; color:#0f172a;}
.sec .s {font-size:.78rem; color:#64748b; margin-top:-2px;}

div[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 18px !important; background:#fff; border:1px solid #e5e7f0 !important;
  box-shadow: 0 8px 24px -16px rgba(15,23,42,.25);
}
div[data-testid="stForm"] {border:none; padding:0; background:transparent;}
label p, div[data-testid="stWidgetLabel"] p {font-size:.85rem !important; font-weight:600 !important; color:#334155 !important;}

div[data-testid="stNumberInput"] input, div[data-testid="stTextInput"] input {
  background:#f8fafc; border-radius:10px; color:#0f172a; font-weight:500;
}
div[data-testid="stNumberInput"] > div > div, div[data-testid="stTextInput"] > div > div {
  border-radius:10px; border:1px solid #dbe0ea; background:#f8fafc;
}
div[data-testid="stNumberInput"] > div > div:focus-within, div[data-testid="stTextInput"] > div > div:focus-within {
  border-color:#6366f1; box-shadow:0 0 0 3px rgba(99,102,241,.15);
}

div[data-testid="stFormSubmitButton"] > button, div.stDownloadButton > button {
  background: linear-gradient(115deg, #4338ca, #6d28d9); color:#fff; border:none;
  border-radius:12px; padding:.75rem 1.2rem; font-weight:700; font-size:1rem; width:100%;
  box-shadow: 0 10px 22px -10px rgba(79,70,229,.7);
}
div[data-testid="stFormSubmitButton"] > button:hover, div.stDownloadButton > button:hover {
  filter:brightness(1.1); color:#fff; border:none;
}

/* ── Result cards ── */
.card {background:#fff; border-radius:16px; padding:20px 22px; border:1px solid #e5e7f0;
       box-shadow:0 8px 24px -16px rgba(15,23,42,.25); height:100%;}
.kpi {border-top:4px solid var(--c,#6366f1);}
.stat-label {font-size:.72rem; color:#64748b; text-transform:uppercase; letter-spacing:.09em; font-weight:700;}
.stat-value {font-size:2.2rem; font-weight:800; color:#0f172a; line-height:1.2; margin-top:4px;}
.stat-value small {font-size:1rem; color:#94a3b8; font-weight:600;}
.stat-sub {font-size:.83rem; color:#64748b; margin-top:2px;}
.badge {display:inline-block; padding:6px 16px; border-radius:999px; color:#fff; font-weight:700; font-size:1.05rem;}

.report-h {display:flex; align-items:baseline; justify-content:space-between; margin:6px 0 14px;}
.report-h h2 {margin:0; font-size:1.5rem; font-weight:800; color:#0f172a; letter-spacing:-.3px;}
.report-h span {color:#64748b; font-size:.9rem;}

.bar-wrap {background:#eef0f7; border-radius:999px; height:10px; overflow:hidden; margin:10px 0 6px;}
.bar-fill {height:100%; border-radius:999px;}
.row-top {display:flex; justify-content:space-between; align-items:center; font-weight:700; color:#0f172a;}
.pill {font-size:.7rem; font-weight:700; padding:3px 10px; border-radius:999px; color:#fff;}

.res {display:flex; gap:14px; align-items:center; background:#fff; border:1px solid #e5e7f0;
      border-radius:14px; padding:13px 18px; margin-bottom:10px;}
.res .ico {font-size:1.35rem; background:#eef2ff; width:44px; height:44px; border-radius:12px;
           display:flex; align-items:center; justify-content:center; flex-shrink:0;}
.res .t {font-weight:700; color:#0f172a;}
.res .m {font-size:.8rem; color:#64748b;}
.res .match {margin-left:auto; text-align:right; font-weight:800; color:#4f46e5; font-size:1.05rem; line-height:1.1;}
.res .match small {display:block; font-size:.65rem; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:.06em;}

.day {background:#fff; border:1px solid #e5e7f0; border-radius:14px; padding:14px 14px; height:100%;}
.day .d {font-weight:800; color:#4f46e5; font-size:.8rem; text-transform:uppercase; letter-spacing:.08em; margin-bottom:8px;}
.day .p {font-weight:700; color:#0f172a; font-size:.86rem;}
.day .s {color:#64748b; font-size:.78rem; margin-top:3px;}

.tip {display:flex; gap:12px; align-items:center; background:#fff; border:1px solid #e5e7f0; border-radius:14px;
      padding:13px 18px; margin-bottom:10px; color:#0f172a; font-weight:500;}
.tip .i {width:36px; height:36px; border-radius:10px; background:#eef2ff; display:flex; align-items:center; justify-content:center;}

button[data-baseweb="tab"] {font-weight:700; color:#64748b;}
button[data-baseweb="tab"][aria-selected="true"] {color:#4338ca;}
.empty {text-align:center; padding:50px 10px; color:#64748b; background:#fff; border:1px dashed #cfd5e3; border-radius:18px;}
.empty .big {font-size:2.6rem;}
.empty h3 {color:#0f172a; margin:6px 0 2px;}
</style>
""",
    unsafe_allow_html=True,
)


def html(s: str):
    """Render HTML without markdown treating indentation as a code block."""
    st.markdown("\n".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


# ───────────────────────── Data + models (cached) ─────────────────────────
@st.cache_resource(show_spinner="Training models…")
def build_system(features, subjects):
    """features/subjects are arguments so the cache refreshes whenever they change."""
    features = list(features)
    rng = np.random.default_rng(42)
    n = 10000
    df = pd.DataFrame({
        "study_hours": rng.uniform(1, 10, n),
        "attendance": rng.uniform(50, 100, n),
        "sleep_hours": rng.uniform(4, 9, n),
        "previous_score": np.clip(rng.normal(65, 15, n), 20, 100),
        "quiz_marks": rng.uniform(1, 10, n),
        "presentation_marks": rng.uniform(1, 5, n),
        "project_marks": rng.uniform(1, 10, n),
        "midterm_marks": rng.uniform(1, 25, n),
        "final_term_marks": rng.uniform(1, 50, n),
    })
    for subject in subjects:
        df[subject] = np.clip(
            df["previous_score"] + 1.5 * df["study_hours"] - 7 + rng.normal(0, 12, n), 10, 100
        )
    df["final_score"] = (
        df["quiz_marks"] + df["presentation_marks"] + df["project_marks"]
        + df["midterm_marks"] + df["final_term_marks"]
    )
    df["category"] = pd.cut(
        df["final_score"], bins=[-1, 50, 65, 80, 101], labels=CATEGORIES
    )
    df = df.round(2)

    X, y = df[features], df["final_score"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_te)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    }
    scores = {}
    for name, model in models.items():
        model.fit(X_tr_s, y_tr)
        scores[name] = r2_score(y_te, model.predict(X_te_s))
    best_name = max(scores, key=scores.get)

    y_cat = df["category"].astype(str)
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(Xc_tr, yc_tr)

    return models[best_name], best_name, scores[best_name], scaler, clf, clf.score(Xc_te, yc_te)


best_model, best_name, best_r2, scaler, clf, clf_acc = build_system(tuple(FEATURES), tuple(SUBJECTS))

# ───────────────────────── Recommendation logic ─────────────────────────
catalog = pd.DataFrame(
    [
        ("Maths Concept Background", "Arithmetic and Algebra Basics", "Beginner", "Video", 30),
        ("Maths Concept Background", "Fractions and Equations Practice", "Beginner", "Practice", 40),
        ("Maths Concept Background", "Basic Maths Quiz", "Beginner", "Quiz", 15),
        ("Maths Concept Background", "Functions and Graphs", "Intermediate", "Video", 45),
        ("Maths Concept Background", "Trigonometry Problem Set", "Intermediate", "Practice", 50),
        ("Maths Concept Background", "Intermediate Maths Quiz", "Intermediate", "Quiz", 20),
        ("Maths Concept Background", "Calculus and Linear Algebra", "Advanced", "Article", 60),
        ("Maths Concept Background", "Advanced Maths Challenge Quiz", "Advanced", "Quiz", 30),
        ("Programming Background", "Python Basics: Variables and Loops", "Beginner", "Video", 40),
        ("Programming Background", "Basic Programming Quiz", "Beginner", "Quiz", 15),
        ("Programming Background", "Functions, Lists and Dictionaries", "Intermediate", "Practice", 50),
        ("Programming Background", "Object Oriented Programming", "Intermediate", "Video", 55),
        ("Programming Background", "Intermediate Programming Quiz", "Intermediate", "Quiz", 20),
        ("Programming Background", "Data Structures and Algorithms", "Advanced", "Article", 70),
        ("Programming Background", "Advanced Coding Challenge Quiz", "Advanced", "Quiz", 30),
        ("Computer Concept Background", "Computer Fundamentals and Hardware", "Beginner", "Video", 35),
        ("Computer Concept Background", "Basic Computer Concepts Quiz", "Beginner", "Quiz", 15),
        ("Computer Concept Background", "Operating Systems and Networking Basics", "Intermediate", "Video", 50),
        ("Computer Concept Background", "Databases and File Systems Practice", "Intermediate", "Practice", 45),
        ("Computer Concept Background", "Intermediate Computer Concepts Quiz", "Intermediate", "Quiz", 20),
        ("Computer Concept Background", "Computer Architecture and Security", "Advanced", "Article", 60),
        ("Computer Concept Background", "Advanced Computer Concepts Quiz", "Advanced", "Quiz", 30),
    ],
    columns=["subject", "title", "level", "type", "minutes"],
)
COMBOS = [(s, l) for s in SUBJECTS for l in LEVELS]
resource_matrix = np.array(
    [np.eye(len(COMBOS))[COMBOS.index((r.subject, r.level))] for r in catalog.itertuples()]
)


def level_from_score(score):
    return 0 if score < 50 else 1 if score < 75 else 2


def status_of(score):
    return "Weak" if score < 60 else "Moderate" if score < 75 else "Strong"


def recommend_resources(scores, top_n=6):
    need = np.zeros(len(COMBOS))
    for subject in SUBJECTS:
        weight = (100 - scores[subject]) / 100
        level = level_from_score(scores[subject])
        need[COMBOS.index((subject, LEVELS[level]))] = weight
        for adj in (level - 1, level + 1):
            if 0 <= adj < 3:
                need[COMBOS.index((subject, LEVELS[adj]))] = 0.3 * weight
    sim = cosine_similarity(need.reshape(1, -1), resource_matrix)[0]
    rec = catalog.copy()
    rec["match"] = (sim * 100).round(0)
    return rec.sort_values("match", ascending=False).head(top_n).reset_index(drop=True)


def quiz_plan(scores):
    rows = []
    for subject, score in sorted(scores.items(), key=lambda x: x[1]):
        rows.append((
            subject, LEVELS[level_from_score(score)],
            15 if score < 50 else 10 if score < 75 else 5,
            "Daily" if score < 50 else "Every 2 days" if score < 75 else "Weekly",
        ))
    return rows


def study_plan(scores, daily_hours):
    order = sorted(scores, key=lambda s: scores[s])
    w = np.array([100 - scores[s] for s in order], dtype=float)
    w = w / w.sum() if w.sum() else np.ones(len(order)) / len(order)
    split = {s: round(float(h), 1) for s, h in zip(order, w * daily_hours * 6)}
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    k = len(order)
    weekly = [
        (d, f"{SHORT[order[i % k]]} · {round(daily_hours * .6, 1)}h",
         f"{SHORT[order[(i + 1) % k]]} · {round(daily_hours * .4, 1)}h")
        for i, d in enumerate(days)
    ]
    weekly.append(("Sun", "Revise weak topics", "Mock quiz + rest"))
    return split, weekly


def make_tips(v):
    tips = []
    if v["study_hours"] < 3: tips.append(("⏰", "Increase daily study time"))
    if v["attendance"] < 75: tips.append(("🏫", "Improve your attendance"))
    if v["sleep_hours"] < 6: tips.append(("😴", "Aim for 6–8 hours of sleep"))
    if v["quiz_marks"] < 6: tips.append(("🧠", "Practice more quizzes"))
    if v["midterm_marks"] < 12.5: tips.append(("📝", "Focus on midterm preparation"))
    if v["final_term_marks"] < 25: tips.append(("🎯", "Focus on final-term preparation"))
    if v["Maths Concept Background"] < 60: tips.append(("📐", "Strengthen your maths concepts"))
    if v["Programming Background"] < 60: tips.append(("💻", "Practice programming fundamentals"))
    if v["Computer Concept Background"] < 60: tips.append(("🖥️", "Revise core computer concepts"))
    return tips or [("✨", "Your habits look great. Stay consistent!")]


# ───────────────────────── Header ─────────────────────────
html("""
<div class="topbar">
  <div class="brand"><div class="logo">🎓</div>
    <div><h1>LearnSmart AI</h1><p>Personalized learning recommendations</p></div></div>
  <div class="chips"><span class="chip">Score prediction</span><span class="chip">Smart resources</span><span class="chip">Weekly plan</span></div>
</div>
""")


def section(n, title, sub):
    html(f'<div class="sec"><div class="n">{n}</div><div><div class="h">{title}</div><div class="s">{sub}</div></div></div>')


def num(label, lo, hi, step, key, fmt=None):
    """Typed numeric input (empty until the student fills it in). Decimals allowed."""
    return st.number_input(
        label, min_value=float(lo), max_value=float(hi), value=None,
        step=float(step), placeholder=f"{lo:g} – {hi:g}", key=key, format=fmt,
    )


def category_of(total):
    return "At Risk" if total <= 50 else "Average" if total <= 65 else "Good" if total <= 80 else "Excellent"


# ───────────────────────── Input form ─────────────────────────
with st.form("student_form"):
    name = st.text_input("Student name", placeholder="Enter your name")
    st.write("")

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            section("1", "Study habits", "Your daily routine")
            study_hours = num("Daily study hours", 0, 16, 0.5, "study_hours")
            attendance = num("Attendance (%)", 0, 100, 1, "attendance")
            sleep_hours = num("Daily sleep hours", 0, 12, 0.5, "sleep_hours")
            gpa = num("Previous exam GPA (1 – 4)", 1, 4, 0.01, "gpa", "%.2f")
    with c2:
        with st.container(border=True):
            section("2", "Assessment marks", "Marks obtained so far")
            quiz = num("Quizzes (out of 10)", 1, 10, 0.5, "quiz")
            presentation = num("Presentation (out of 5)", 1, 5, 0.5, "presentation")
            project = num("Major project (out of 10)", 1, 10, 0.5, "project")
            midterm = num("Midterm (out of 25)", 1, 25, 0.5, "midterm")
    with c3:
        with st.container(border=True):
            section("3", "Background & plan", "Skills and your final-term goal")
            maths = num("Maths concepts (%)", 0, 100, 1, "maths")
            prog = num("Programming (%)", 0, 100, 1, "prog")
            comp = num("Computer concepts (%)", 0, 100, 1, "comp")
            target = num("Target final term marks (out of 50)", 1, 50, 0.5, "target")
            available = num("Study hours per day for plan", 1, 12, 0.5, "available")

    st.write("")
    submitted = st.form_submit_button("Generate my report")

if submitted:
    required = {
        "Daily study hours": study_hours, "Attendance": attendance, "Daily sleep hours": sleep_hours,
        "Previous exam GPA": gpa, "Quizzes": quiz, "Presentation": presentation,
        "Major project": project, "Midterm": midterm,
        "Maths concepts": maths, "Programming": prog, "Computer concepts": comp,
        "Target final term marks": target,
        "Study hours per day for plan": available,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        st.error("Please fill in: " + ", ".join(missing))
    else:
        previous = gpa / 4 * 100  # GPA (1-4) converted to the 0-100 scale the model was trained on
        row = pd.DataFrame(
            [[study_hours, attendance, sleep_hours, previous, quiz, presentation,
              project, midterm, target, maths, prog, comp]],
            columns=FEATURES,
        )
        predicted = float(np.clip(best_model.predict(scaler.transform(row))[0], 0, 100))
        st.session_state["result"] = dict(
            name=(name or "").strip() or "Student",
            values=row.iloc[0].to_dict(),
            scores=dict(zip(SUBJECTS, [maths, prog, comp])),
            total=quiz + presentation + project + midterm,
            predicted=predicted,
            category=clf.predict(row)[0],
            proba=dict(zip(clf.classes_, clf.predict_proba(row)[0])),
            hours=available,
            gpa=gpa,
            target=target,
        )

# ───────────────────────── Results ─────────────────────────
res = st.session_state.get("result")
st.write("")

if not res:
    html("""
    <div class="empty"><div class="big">📊</div>
    <h3>Your report will appear here</h3>
    <p>Enter your details above and click <b>Generate my report</b>.</p></div>
    """)
    st.stop()

scores, cat = res["scores"], res["category"]
html(f'<div class="report-h"><h2>Report for {res["name"]}</h2><span>Based on {best_name}</span></div>')

a, b, c = st.columns(3, gap="medium")
with a:
    html(f"""<div class="card kpi" style="--c:#6366f1"><div class="stat-label">Predicted score</div>
    <div class="stat-value">{res['predicted']:.1f} <small>/ 100</small></div>
    <div class="stat-sub">If you reach your final term target</div></div>""")
with b:
    html(f"""<div class="card kpi" style="--c:{CAT_COLOR[cat]}"><div class="stat-label">Performance</div>
    <div style="margin:10px 0 8px"><span class="badge" style="background:{CAT_COLOR[cat]}">{cat}</span></div>
    <div class="stat-sub">Confidence {max(res['proba'].values()) * 100:.0f}%</div></div>""")
with c:
    html(f"""<div class="card kpi" style="--c:#0ea5e9"><div class="stat-label">Marks so far</div>
    <div class="stat-value">{res['total']:.1f} <small>/ 50</small></div>
    <div class="stat-sub">Before the final term</div></div>""")

st.write("")

g1, g2 = st.columns(2, gap="medium")
with g1:
    with st.container(border=True):
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=res["predicted"],
            number={"font": {"size": 42, "color": "#0f172a"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": CAT_COLOR[cat], "thickness": 0.3},
                "bgcolor": "#f1f5f9", "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#fee2e2"},
                    {"range": [50, 65], "color": "#fef3c7"},
                    {"range": [65, 80], "color": "#dbeafe"},
                    {"range": [80, 100], "color": "#d1fae5"},
                ],
            },
        ))
        gauge.update_layout(height=250, margin=dict(l=25, r=25, t=25, b=5), paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(family="Inter"))
        st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})
with g2:
    with st.container(border=True):
        probs = [res["proba"].get(k, 0) * 100 for k in CATEGORIES]
        fig = go.Figure(go.Bar(
            x=probs, y=CATEGORIES, orientation="h",
            marker_color=[CAT_COLOR[k] for k in CATEGORIES],
            text=[f"{p:.0f}%" for p in probs], textposition="outside",
        ))
        fig.update_layout(
            height=250, margin=dict(l=10, r=40, t=35, b=5), title=dict(text="Category chances", font=dict(size=14)),
            xaxis=dict(range=[0, 115], visible=False), yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#0f172a", family="Inter"),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

st.write("")
t1, t2, t3, t4 = st.tabs(["Strengths", "Resources", "Study plan", "Tips"])

with t1:
    st.write("")
    cols = st.columns(3, gap="medium")
    for col, subject in zip(cols, SUBJECTS):
        sc = scores[subject]
        stt = status_of(sc)
        with col:
            html(f"""<div class="card">
            <div class="row-top"><span>{SUBJECT_ICON[subject]} {SHORT[subject]}</span>
            <span class="pill" style="background:{STATUS_COLOR[stt]}">{stt}</span></div>
            <div class="bar-wrap"><div class="bar-fill" style="width:{sc}%;background:{STATUS_COLOR[stt]}"></div></div>
            <div class="stat-sub">{sc:g}% &nbsp;·&nbsp; Suggested level: <b>{LEVELS[level_from_score(sc)]}</b></div>
            </div>""")

with t2:
    st.write("")
    for r in recommend_resources(scores).itertuples():
        html(f"""<div class="res"><div class="ico">{TYPE_ICON[r.type]}</div>
        <div><div class="t">{r.title}</div>
        <div class="m">{SHORT[r.subject]} · {r.level} · {r.type} · {r.minutes} min</div></div>
        <div class="match">{r.match:.0f}%<small>match</small></div></div>""")

with t3:
    st.write("")
    split, weekly = study_plan(scores, res["hours"])

    tgt = res["target"]
    proj = res["total"] + tgt
    pcat = category_of(proj)
    html(f"""<div class="card" style="margin-bottom:16px">
    <div class="stat-label">🎯 Final term plan</div>
    <div style="display:flex;gap:34px;flex-wrap:wrap;margin-top:10px;align-items:flex-end">
      <div><div class="stat-sub">Marks so far</div><div class="stat-value">{res['total']:.1f} <small>/ 50</small></div></div>
      <div><div class="stat-sub">Final term target</div><div class="stat-value">{tgt:g} <small>/ 50</small></div></div>
      <div><div class="stat-sub">Projected total</div><div class="stat-value">{proj:.1f} <small>/ 100</small></div></div>
      <div><span class="badge" style="background:{CAT_COLOR[pcat]}">{pcat}</span></div>
    </div>
    <div class="bar-wrap" style="margin-top:16px"><div class="bar-fill" style="width:{min(proj, 100):.0f}%;background:#6366f1"></div></div>
    <div class="stat-sub">Target is {tgt / 50 * 100:.0f}% of the final term paper</div></div>""")

    qcols = st.columns(3, gap="medium")
    for col, (subject, level, q, freq) in zip(qcols, quiz_plan(scores)):
        with col:
            html(f"""<div class="card"><div class="stat-label">{SUBJECT_ICON[subject]} {SHORT[subject]} · {split[subject]} h / week</div>
            <div class="stat-value" style="font-size:1.45rem">{q} questions · {freq}</div>
            <div class="stat-sub">Quiz level: {level}</div></div>""")
    st.write("")
    day_cols = st.columns(7, gap="small")
    for col, (d, p, s) in zip(day_cols, weekly):
        with col:
            html(f'<div class="day"><div class="d">{d}</div><div class="p">{p}</div><div class="s">{s}</div></div>')

with t4:
    st.write("")
    for icon, text in make_tips(res["values"]):
        html(f'<div class="tip"><div class="i">{icon}</div><div>{text}</div></div>')

# Download
st.write("")
weak = [SHORT[s] for s in SUBJECTS if status_of(scores[s]) == "Weak"]
report = pd.DataFrame([{
    "Student": res["name"],
    "Marks So Far (out of 50)": round(res["total"], 2),
    "Projected Total": round(res["total"] + res["target"], 2),
    "Predicted Score": round(res["predicted"], 2),
    "Performance": cat,
    "Previous GPA": res["gpa"],
    "Final Term Target": res["target"],
    "Maths Concept Background": scores[SUBJECTS[0]],
    "Programming Background": scores[SUBJECTS[1]],
    "Computer Concept Background": scores[SUBJECTS[2]],
    "Weak Areas": ", ".join(weak) or "None",
}])
_, mid, _ = st.columns([1, 1, 1])
with mid:
    st.download_button(
        "Download report (CSV)", report.to_csv(index=False).encode(),
        "learnsmart_student_report.csv", "text/csv",
    )

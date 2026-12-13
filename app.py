from pathlib import Path
import numpy as np, pandas as pd, streamlit as st, torch
from torch import nn

COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return self.net(x)

st.set_page_config(page_title="Fraud Review Desk", page_icon="🛡️", layout="wide")

# same as: --theme.base light --theme.primaryColor "#12343B"
if st.get_option("theme.base") != "light":
    st._config.set_option("theme.base", "light")
    st._config.set_option("theme.primaryColor", "#12343B")
    st.rerun()
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700&family=Source+Sans+3:wght@400;600&display=swap');
.stApp{background:#EEF3F2;color:#12343B;font-family:'Source Sans 3',sans-serif}
.stApp h1,.stApp h2,.stApp h3{font-family:'Sora',sans-serif;color:#12343B}
[data-testid="stSidebar"]{background:#12343B}
[data-testid="stSidebar"] *{color:#EEF3F2}
.slip{background:#fff;border-radius:14px;border-top:10px solid var(--c);padding:20px 24px;margin-bottom:12px}
.slip .who{font-weight:600}
.slip .verdict{font:700 2.3rem 'Sora',sans-serif;color:var(--c)}
.gauge{position:relative;height:14px;background:#DCE6E4;border-radius:7px;margin:34px 0 8px}
.fill{height:100%;border-radius:7px;background:var(--c)}
.mark{position:absolute;top:-8px;width:3px;height:30px;background:#12343B}
.mark span{position:absolute;bottom:31px;transform:translateX(-50%);font-size:.8rem;white-space:nowrap}
.note{font-weight:600;color:#C2342F}
table.t{width:100%;border-collapse:collapse;background:#fff;margin-bottom:18px}
table.t th,table.t td{padding:8px 12px;border-bottom:1px solid #DCE6E4;text-align:left;color:#12343B}
.scroll{overflow-x:auto}
/* keep text readable even when Streamlit is in dark mode */
.stApp [data-testid="stMain"] :is(label,p,span,li,summary,small){color:#12343B}
.stApp [data-testid="stSidebar"] :is(label,p,span){color:#EEF3F2}
.stApp [data-testid="stHeader"]{background:#EEF3F2}
.stApp [data-baseweb="select"]>div,.stApp [data-testid="stFileUploaderDropzone"],
.stApp [data-testid="stFileUploaderDropzone"] button,.stApp [data-testid="stExpander"] details{background:#fff;color:#12343B}
[data-baseweb="popover"] ul,[data-baseweb="popover"] li{background:#fff !important;color:#12343B !important}
.stApp .slip .verdict{color:var(--c)}
.stApp .note{color:#C2342F}
</style>""", unsafe_allow_html=True)

def table(df, index=False):
    st.markdown('<div class="scroll">' + df.to_html(index=index, classes="t", border=0) + '</div>', unsafe_allow_html=True)

def matrix(tp, fn, fp, tn):
    return pd.DataFrame([[tp, fn], [fp, tn]], index=["Actual fraud", "Actual genuine"],
                        columns=["Predicted fraud", "Predicted genuine"])

def scores(state, frame, demo):
    m = FraudNet(); m.load_state_dict(state); m.eval()
    x = (frame[COLS].values - np.array(demo["mean"])) / np.array(demo["scale"])
    with torch.no_grad():
        return m, torch.tensor(x, dtype=torch.float32), torch.sigmoid(m(torch.tensor(x, dtype=torch.float32))).view(-1).numpy()

def reasons(m, x):
    """How much each feature moves the raw score, compared with an average transaction value."""
    changed = x.repeat(30, 1)
    changed[range(30), range(30)] = 0.0
    with torch.no_grad():
        effect = (m(x) - m(changed)).view(-1).numpy()
    t = pd.DataFrame({"Feature": COLS, "Effect": effect.round(2)})
    t = t.loc[t.Effect.abs().sort_values(ascending=False).index[:5]]
    t["Direction"] = np.where(t.Effect > 0, "towards fraud", "towards genuine")
    return t

def read_input():
    up = st.file_uploader("Upload transactions (CSV), or use the test samples", type="csv")
    if up is None:
        return pd.read_csv("demo_transactions.csv")
    try:
        df = pd.read_csv(up)
    except Exception:
        st.error("This file could not be read. Please upload a valid CSV file."); return None
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing)); return None
    if df.empty:
        st.error("The file has no rows."); return None
    if not np.isfinite(df[COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)).all():
        st.error("Some cells are empty or not numbers. Please correct the file."); return None
    df[COLS] = df[COLS].apply(pd.to_numeric)
    if "Class" in df and not df.Class.isin([0, 1]).all():
        st.error("The Class column must contain only 0 or 1."); return None
    return df

def slip(name, p, thr):
    flag = p >= thr
    colour = "#C2342F" if flag else "#1F7A5A"
    st.markdown(f"""<div class="slip" style="--c:{colour}">
<div class="who">{name}</div><div class="verdict">{"Fraud" if flag else "Genuine"}</div>
<div class="gauge"><div class="fill" style="width:{p*100:.1f}%"></div>
<div class="mark" style="left:{thr*100:.1f}%"><span>fraud line {thr:.3f}</span></div></div>
<div>Fraud score {p:.4f}</div></div>""", unsafe_allow_html=True)
    return flag

def check_page():
    st.title("Is this transaction fraud?")
    st.write("Two models judge the same payment. One was trained normally, one with privacy protection.")
    if not Path("demo_models.pt").exists():
        st.error("First run: python train_demo.py"); return
    demo = torch.load("demo_models.pt", weights_only=False)
    df = read_input()
    if df is None:
        return
    df = df.reset_index(drop=True)
    if "Class" in df:
        choice = st.radio("Show", ["All", "Frauds", "Genuine", "Missed by private model"], horizontal=True)
        state, thr = demo["models"]["Private (DP noise 1.0)"]
        if choice == "Frauds":
            df = df[df.Class == 1]
        elif choice == "Genuine":
            df = df[df.Class == 0]
        elif choice == "Missed by private model":
            df = df[(df.Class == 1) & (scores(state, df, demo)[2] < thr)]
    if df.empty:
        st.info("No transactions match this choice."); return
    i = st.selectbox("Transaction", df.index, format_func=lambda k: f"Row {k}, amount {df.Amount[k]:,.2f}")
    row = df.loc[[i]]
    actual = int(row.Class.iloc[0]) if "Class" in df else None
    if actual is not None:
        st.subheader("Actually: " + ("fraud" if actual else "genuine"))
    for col, (name, (state, thr)) in zip(st.columns(2), demo["models"].items()):
        m, x, p = scores(state, row, demo)
        with col:
            flag = slip(name, float(p[0]), thr)
            if actual == 1 and not flag:
                st.markdown('<p class="note">Missed fraud (false negative)</p>', unsafe_allow_html=True)
            elif actual == 0 and flag:
                st.markdown('<p class="note">False alarm (false positive)</p>', unsafe_allow_html=True)
            st.write("Main features behind this score")
            table(reasons(m, x))
    st.caption("V1 to V28 are anonymised. These effects describe the model, not the cause of fraud.")
    with st.expander("See all values for this transaction"):
        table(row.T.rename(columns={i: "Value"}), index=True)

def matrix_page():
    st.title("Caught and missed")
    st.write("Full test set from split 42, with the real class balance. One trained model of each type.")
    if not Path("confusion_full_test.csv").exists():
        st.info("Run python train_demo.py to create these counts."); return
    for col, r in zip(st.columns(2), pd.read_csv("confusion_full_test.csv").itertuples()):
        with col:
            st.subheader(r.Model)
            st.write(f"Recall {r.TP / (r.TP + r.FN):.1%}, precision {r.TP / max(r.TP + r.FP, 1):.1%}")
            table(matrix(r.TP, r.FN, r.FP, r.TN), index=True)

def load(name):
    files = sorted(Path(".").glob(f"results_split*/{name}"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

def average(name, keys):
    return load(name).groupby(keys, sort=False)[["AUPRC", "Recall", "F1"]].mean().round(3).reset_index()

def results_page():
    st.title("What privacy costs")
    st.write("Averages over all five splits.")
    noisy = load("privacy_utility_runs.csv")
    noisy = noisy[noisy.noise > 0].groupby("noise")[["AUPRC", "Recall"]].mean()
    noisy.index = [f"noise {n}" for n in noisy.index]
    st.line_chart(noisy, color=["#12343B", "#D9822B"])
    for title, name, keys in [("Privacy levels", "privacy_utility_runs.csv", ["Setting"]),
                              ("Where the loss comes from", "fair_comparison_ladder.csv", ["Step"]),
                              ("Three banks training together", "federated_runs.csv", ["Partition", "Method"])]:
        st.subheader(title)
        table(average(name, keys))

PAGES = {"Check a transaction": check_page, "Caught and missed": matrix_page, "Research results": results_page}
with st.sidebar:
    st.header("Fraud Review Desk")
    page = st.radio("Go to", list(PAGES))
PAGES[page]()

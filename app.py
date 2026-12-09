import hashlib
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Secure Federated Learning", layout="wide")

HOSPITALS = ["Hospital A", "Hospital B", "Hospital C"]
TARGET = "class of diagnosis"
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
USERS = {"admin": ("admin123", "Admin"), "doctor": ("doctor123", "Doctor"), "regulator": ("regulator123", "Regulator")}
PAGES = {"Admin": ["Dashboard", "Training", "Ledger", "Event log"],
         "Doctor": ["Dashboard", "Prediction"],
         "Regulator": ["Dashboard", "Ledger", "Compliance", "Event log"]}


@st.cache_resource
def store():
    return {"out": None, "events": [], "predictions": []}


def log(event):
    store()["events"].append({"Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                              "User": st.session_state["user"], "Role": st.session_state["role"], "Event": event})


@st.cache_data
def load_data():
    df = pd.read_excel("mesothelioma.xlsx", sheet_name="Data").drop_duplicates().dropna()
    X = df.drop(columns=TARGET)
    y = (df[TARGET] == 2).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=1)
    scaler = StandardScaler().fit(X_train)
    return (scaler.transform(X_train), scaler.transform(X_test), y_train.values, y_test.values,
            X_test.reset_index(drop=True), scaler, X_train.median())


def split_hospitals(X, y, non_iid):
    rng = np.random.RandomState(0)
    order = rng.permutation(len(X))
    if non_iid:
        order = order[np.argsort(y[order] + rng.rand(len(X)) * 2.5)]
    cut = [int(0.5 * len(X)), int(0.8 * len(X))]
    return {h: (X[i], y[i]) for h, i in zip(HOSPITALS, np.split(order, cut))}


def train_local(global_w, X, y):
    model = LogisticRegression(warm_start=True, max_iter=3)
    model.fit(X, y)
    model.coef_ = global_w[:-1].reshape(1, -1)
    model.intercept_ = global_w[-1:]
    model.fit(X, y)
    return np.append(model.coef_[0], model.intercept_[0])


def to_hash(weights, previous):
    return hashlib.sha256((previous + str(np.round(weights, 6).tolist())).encode()).hexdigest()


def fedavg(updates):
    total = sum(n for _, n in updates)
    return sum(w * n / total for w, n in updates)


def predict_proba(w, X):
    return 1 / (1 + np.exp(-(X @ w[:-1] + w[-1])))


def scores(w, X, y):
    p = predict_proba(w, X)
    pred = (p >= 0.5).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, p), "Log loss": log_loss(y, p)}


def fit_weights(X, y, iterations):
    model = LogisticRegression(max_iter=iterations).fit(X, y)
    return np.append(model.coef_[0], model.intercept_[0])


def federated_training(hospitals, rounds, attacker, verify):
    w = np.zeros(X_test.shape[1] + 1)
    ledger, history, previous, check_time = [], [], "GENESIS", 0.0
    for r in range(1, rounds + 1):
        accepted = []
        for name, (X, y) in hospitals.items():
            update = train_local(w, X, y)
            logged = to_hash(update, previous)
            sent = -3 * update if name == attacker else update
            start = time.perf_counter()
            ok = to_hash(sent, previous) == logged
            check_time += time.perf_counter() - start
            if ok or not verify:
                accepted.append((sent, len(y)))
            ledger.append({"Round": r, "Hospital": name, "Samples": len(y), "Previous": previous, "Hash": logged,
                           "Status": "Verified" if ok else ("Rejected" if verify else "Tampered, accepted")})
            previous = logged
        if accepted:
            w = fedavg(accepted)
        history.append({"Round": r, "Updates used": len(accepted), **scores(w, X_test, y_test)})
    return w, pd.DataFrame(history), pd.DataFrame(ledger), check_time / rounds * 1000


def chain_intact(ledger):
    links = [("GENESIS", *ledger["Previous"].iloc[:1])] + list(zip(ledger["Hash"].iloc[:-1], ledger["Previous"].iloc[1:]))
    return all(a == b for a, b in links)


def need_model():
    if store()["out"] is None:
        st.info("No model trained yet. The admin starts training from the Training page.")
        return None
    return store()["out"]


def login():
    st.title("Secure Federated Learning on Mesothelioma Patient Data")
    st.caption("Three hospitals train one model together. Only model weights are shared, never patient rows.")
    with st.form("login"):
        user = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            if user in USERS and USERS[user][0] == password:
                st.session_state["user"], st.session_state["role"] = user, USERS[user][1]
                log("Logged in")
                st.rerun()
            st.error("Wrong username or password")
    st.caption("Demo accounts: admin / admin123, doctor / doctor123, regulator / regulator123")


def dashboard():
    st.header("Metrics dashboard")
    out = need_model()
    if out is None:
        return
    final = out["history"].iloc[-1]
    for col, m in zip(st.columns(5), METRICS):
        col.metric(m, f"{final[m]:.3f}", f"{final[m] - out['central'][m]:+.3f} vs centralized")

    gap = out["central"]["Accuracy"] - final["Accuracy"]
    if gap <= 0.05:
        st.success(f"Federated accuracy is within {gap:.1%} of the centralized model (target: 5%).")
    else:
        st.warning(f"Federated accuracy is {gap:.1%} below the centralized model (target: 5%).")

    left, right = st.columns(2)
    left.subheader("Metrics per round")
    left.line_chart(out["history"].set_index("Round")[["Accuracy", "F1", "ROC-AUC", "Log loss"]])
    right.subheader("Accuracy comparison")
    right.bar_chart(pd.Series({"Federated": final["Accuracy"], "Centralized": out["central"]["Accuracy"], **out["alone"]},
                              name="Accuracy"))

    st.subheader("All metrics")
    table = pd.DataFrame({"Federated": final[METRICS + ["Log loss"]], "Centralized": pd.Series(out["central"])})
    st.dataframe(table.round(4), width="stretch")

    ledger = out["ledger"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rounds", len(out["history"]))
    c2.metric("Verified updates", int((ledger["Status"] == "Verified").sum()))
    c3.metric("Tampered updates", int((ledger["Status"] != "Verified").sum()))
    c4.metric("Verification time per round", f"{out['check_ms']:.3f} ms")
    st.caption(f"Trained by {out['by']} at {out['time']}. " + ", ".join(f"{k}: {v}" for k, v in out["settings"].items()))


def training():
    st.header("Training control")
    left, right = st.columns(2)
    rounds = left.slider("Federated rounds", 1, 15, 8)
    non_iid = left.checkbox("Uneven (non-IID) data across hospitals")
    offline = right.multiselect("Offline hospitals", HOSPITALS)
    attacker = right.selectbox("Hospital that tampers with its update", ["None"] + HOSPITALS)
    if attacker != "None":
        right.warning(f"{attacker} will tamper with its update in every round.")
    verify = right.checkbox("Blockchain verification on", value=True)

    hospitals = split_hospitals(X_train, y_train, non_iid)
    st.subheader("Hospital nodes and their private data")
    for col, (name, (X, y)) in zip(st.columns(3), hospitals.items()):
        col.metric(name, f"{len(y)} patients", "Offline" if name in offline else "Online", delta_color="off")
        col.write(f"Mesothelioma: {int(y.sum())}  |  Healthy: {int(len(y) - y.sum())}")
    st.info(f"Each hospital shares only {X_train.shape[1] + 1} numbers (model weights). Patient rows stay inside the hospital.")

    if st.button("Start training", type="primary", disabled=len(offline) == len(HOSPITALS)):
        online = {h: d for h, d in hospitals.items() if h not in offline}
        w, history, ledger, check_ms = federated_training(online, rounds, attacker, verify)
        X_all = np.vstack([X for X, _ in online.values()])
        y_all = np.concatenate([y for _, y in online.values()])
        central = scores(fit_weights(X_all, y_all, 3 * rounds), X_test, y_test)
        alone = {f"{h} alone": scores(fit_weights(X, y, 3 * rounds), X_test, y_test)["Accuracy"] for h, (X, y) in online.items()}
        settings = {"Rounds": rounds, "Non-IID": non_iid, "Offline": ", ".join(offline) or "None",
                    "Attacker": attacker, "Verification": verify}
        store()["out"] = dict(w=w, history=history, ledger=ledger, central=central, alone=alone, check_ms=check_ms,
                              settings=settings, by=st.session_state["user"], time=datetime.now().strftime("%H:%M:%S"))
        log(f"Trained {rounds} rounds with {len(online)} hospitals, attacker {attacker}, verification {verify}")
        for _, row in ledger[ledger["Status"] != "Verified"].iterrows():
            log(f"Round {row['Round']}: {row['Hospital']} update {row['Status'].lower()}")
        st.success("Training finished. Open the Dashboard to see the results.")


def prediction():
    st.header("Patient prediction")
    out = need_model()
    if out is None:
        return
    mode = st.radio("Patient data", ["Choose an existing test patient", "Enter a new patient"], horizontal=True)
    if mode == "Choose an existing test patient":
        i = st.number_input("Test patient number", 0, len(y_test) - 1, 0)
        row = X_raw.iloc[[i]]
        label = f"Test patient {i}"
        actual = "Mesothelioma" if y_test[i] == 1 else "Healthy"
        st.dataframe(row, hide_index=True)
    else:
        label = st.text_input("Patient ID", "New patient")
        fields = st.columns(4)
        values = {c: fields[n % 4].number_input(c, value=float(defaults[c]), key=f"new_{c}") for n, c in enumerate(X_raw.columns)}
        row = pd.DataFrame([values])
        actual = "Unknown (new patient)"

    p = float(predict_proba(out["w"], scaler.transform(row))[0])
    result = "Mesothelioma" if p >= 0.5 else "Healthy"
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", result)
    c2.metric("Probability of mesothelioma", f"{p:.1%}")
    c3.metric("Actual diagnosis", actual)

    if st.button("Save prediction to record"):
        store()["predictions"].append({"Time": datetime.now().strftime("%H:%M:%S"), "Doctor": st.session_state["user"],
                                       "Patient": label, "Prediction": result, "Probability": round(p, 3)})
        log(f"Saved prediction for {label}: {result}")
    mine = [r for r in store()["predictions"] if r["Doctor"] == st.session_state["user"]]
    if mine:
        st.subheader("My saved predictions")
        st.dataframe(pd.DataFrame(mine), hide_index=True, width="stretch")


def ledger_page():
    st.header("Blockchain ledger")
    out = need_model()
    if out is None:
        return
    ledger = out["ledger"]
    if chain_intact(ledger):
        st.success("Hash chain intact: every entry links to the hash of the entry before it.")
    else:
        st.error("Hash chain broken.")
    if (ledger["Status"] != "Verified").any():
        st.error("Tampered updates found. Rejected updates were left out of FedAvg.")
    hospital = st.selectbox("Filter by hospital", ["All"] + HOSPITALS)
    view = ledger if hospital == "All" else ledger[ledger["Hospital"] == hospital]
    view = view.assign(Previous=view["Previous"].str[:16], Hash=view["Hash"].str[:16])
    st.dataframe(view, hide_index=True, width="stretch")


def compliance():
    st.header("Privacy and compliance")
    out = need_model()
    if out is None:
        return
    ledger, final = out["ledger"], out["history"].iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Patient rows sent to aggregator", 0)
    c2.metric("Numbers shared per update", X_train.shape[1] + 1)
    c3.metric("Updates logged on ledger", len(ledger))

    verified = (ledger["Status"] == "Verified").all() or out["settings"]["Verification"]
    close = out["central"]["Accuracy"] - final["Accuracy"] <= 0.05
    checks = pd.DataFrame([
        ["R1 Raw data stays at the hospital", True, "Only weight vectors leave each node"],
        ["R2 Updates combined into one model", True, "FedAvg weighted by sample count"],
        ["R3 Every update logged and verified", verified, "SHA-256 hash chain checked each round"],
        ["R4 Role-based access", True, "Separate Admin, Doctor and Regulator logins"],
        ["R5 De-identified data", True, "Public dataset with no names or IDs"],
        ["R6 Performance reported", close, "Federated accuracy within 5% of centralized"],
    ], columns=["Requirement", "Passed", "Evidence"])
    st.subheader("Requirement traceability")
    st.dataframe(checks, hide_index=True, width="stretch")

    st.subheader("Legal principles")
    st.dataframe(pd.DataFrame([
        ["HIPAA (USA)", "Minimum necessary data", "Patient rows never leave the hospital"],
        ["GDPR (EU)", "Data minimisation and accountability", "Only weights shared, audit trail on ledger"],
        ["DPDP Act (India)", "Purpose limitation and security safeguards", "Role-based access and tamper detection"],
    ], columns=["Law", "Principle", "How the system meets it"]), hide_index=True, width="stretch")


def event_log():
    st.header("Event log")
    events = store()["events"]
    st.dataframe(pd.DataFrame(events[::-1]), hide_index=True, width="stretch")


X_train, X_test, y_train, y_test, X_raw, scaler, defaults = load_data()

if "user" not in st.session_state:
    login()
    st.stop()

role = st.session_state["role"]
with st.sidebar:
    st.write(f"Logged in as **{st.session_state['user']}** ({role})")
    page = st.radio("Page", PAGES[role])
    if st.button("Log out"):
        log("Logged out")
        st.session_state.clear()
        st.rerun()

st.title("Secure Federated Learning on Mesothelioma Patient Data")
{"Dashboard": dashboard, "Training": training, "Prediction": prediction, "Ledger": ledger_page,
 "Compliance": compliance, "Event log": event_log}[page]()

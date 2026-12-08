import hashlib
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Federated Learning Demo", layout="wide")

HOSPITALS = ["Hospital A", "Hospital B", "Hospital C"]
TARGET = "class of diagnosis"


@st.cache_data
def load_data():
    df = pd.read_excel("mesothelioma.xlsx", sheet_name="Data")
    X = df.drop(columns=TARGET)
    y = (df[TARGET] == 2).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=1)
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train.values, y_test.values, X.columns


def split_hospitals(X, y):
    rng = np.random.RandomState(0)
    order = rng.permutation(len(X))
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
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, p), "Log loss": log_loss(y, p)}


def federated_training(hospitals, X_test, y_test, rounds, attacker, verify):
    w = np.zeros(X_test.shape[1] + 1)
    ledger, history, previous = [], [], "GENESIS"
    for r in range(1, rounds + 1):
        accepted = []
        for name, (X, y) in hospitals.items():
            update = train_local(w, X, y)
            logged = to_hash(update, previous)
            sent = -3 * update if name == attacker else update
            ok = to_hash(sent, previous) == logged
            if ok or not verify:
                accepted.append((sent, len(y)))
            ledger.append({"Round": r, "Hospital": name, "Samples": len(y), "Hash": logged[:20],
                           "Status": "Verified" if ok else ("Rejected" if verify else "Tampered, accepted")})
            previous = logged
        if accepted:
            w = fedavg(accepted)
        history.append({"Round": r, **scores(w, X_test, y_test)})
    return w, pd.DataFrame(history), pd.DataFrame(ledger)


X_train, X_test, y_train, y_test, features = load_data()
hospitals = split_hospitals(X_train, y_train)

st.title("Secure Federated Learning on Mesothelioma Patient Data")
st.caption("Three hospitals train one model together. Only model weights are shared, never patient rows.")

with st.sidebar:
    rounds = st.slider("Federated rounds", 1, 15, 8)
    attacker = st.selectbox("Hospital that tampers with its update", ["None"] + HOSPITALS)
    verify = st.checkbox("Blockchain verification on", value=True)
    run = st.button("Start training", type="primary")

st.subheader("1. Hospitals and their private data")
cols = st.columns(3)
for col, (name, (X, y)) in zip(cols, hospitals.items()):
    col.metric(name, f"{len(y)} patients")
    col.write(f"Mesothelioma: {int(y.sum())}  |  Healthy: {int(len(y) - y.sum())}")
st.info(f"Each hospital shares only {X_train.shape[1] + 1} numbers (model weights). Patient rows stay inside the hospital.")

if run:
    w, history, ledger = federated_training(hospitals, X_test, y_test, rounds, attacker, verify)
    X_all, y_all = np.vstack([h[0] for h in hospitals.values()]), np.concatenate([h[1] for h in hospitals.values()])
    central = LogisticRegression(max_iter=3 * rounds).fit(X_all, y_all)
    w_central = np.append(central.coef_[0], central.intercept_[0])
    alone = {}
    for name, (X, y) in hospitals.items():
        model = LogisticRegression(max_iter=3 * rounds).fit(X, y)
        alone[name] = scores(np.append(model.coef_[0], model.intercept_[0]), X_test, y_test)["Accuracy"]
    st.session_state["out"] = dict(w=w, history=history, ledger=ledger, central=scores(w_central, X_test, y_test), alone=alone)

out = st.session_state.get("out")
if out:
    st.subheader("2. Training rounds")
    st.line_chart(out["history"].set_index("Round")[["Accuracy", "ROC-AUC", "Log loss"]])

    st.subheader("3. Blockchain ledger")
    if (out["ledger"]["Status"] != "Verified").any():
        st.error("Tampering detected in the ledger.")
    st.dataframe(out["ledger"], hide_index=True, width="stretch")

    st.subheader("4. Federated vs centralized vs hospital alone")
    final = out["history"].iloc[-1].drop("Round")
    table = pd.DataFrame({"Federated": final, "Centralized": pd.Series(out["central"])})
    st.dataframe(table.round(4), width="stretch")
    st.write("Accuracy when each hospital trains alone: " + ", ".join(f"{k} {v:.3f}" for k, v in out["alone"].items()))

    st.subheader("5. Predict for a test patient")
    i = st.number_input("Patient number", 0, len(y_test) - 1, 0)
    p = float(predict_proba(out["w"], X_test[i:i + 1])[0])
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", "Mesothelioma" if p >= 0.5 else "Healthy")
    c2.metric("Probability of mesothelioma", f"{p:.1%}")
    c3.metric("Actual", "Mesothelioma" if y_test[i] == 1 else "Healthy")

# -*- coding: utf-8 -*-
"""Chấm một log đăng nhập SSH bằng các mô hình học trên dữ liệu tự sinh (seed 42).

Cách dùng (Windows/Linux/Mac, Python 3.9+):
    pip install numpy pandas scikit-learn lightgbm
    python run_lab_eval.py                       # dùng file mặc định cùng thư mục
    python run_lab_eval.py --events log_cua_ban.csv --out ket_qua.csv

Cần cùng thư mục (hoặc chỉ đường dẫn bằng tham số):
    2_tu_sinh.py            (hàm tính đặc trưng, bạn đã có)
    tu_sinh_features.csv    (dữ liệu huấn luyện, bạn đã có)
    lab_events_anonymized.csv  (log của bạn: cột ts, src_ip, username, success; success=1 là đăng nhập đúng)
Nếu bạn có log sshd thô, chạy trước:  python lab_log_analysis.py ssh_log.txt   -> tạo lab_events_anonymized.csv
Giả định: mọi sự kiện trong log là lành tính (nhãn 0), nên mọi báo động đều là báo động nhầm.
"""
import os, sys, argparse, importlib.util, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--events", default=os.path.join(HERE, "lab_events_anonymized.csv"))
ap.add_argument("--train", default=os.path.join(HERE, "tu_sinh_features.csv"))
ap.add_argument("--tsinh", default=os.path.join(HERE, "2_tu_sinh.py"))
ap.add_argument("--out", default=os.path.join(HERE, "lab_model_results.csv"))
ap.add_argument("--budgets", default="5,10,20")
a = ap.parse_args()
SEED, BUF = 42, 24
BUDGETS = [int(x) for x in a.budgets.split(",")]

spec = importlib.util.spec_from_file_location("tsinh", a.tsinh); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

T = pd.read_csv(a.train); T["ts"] = pd.to_datetime(T.ts, format="mixed", utc=True)
T["day"] = T.ts.dt.strftime("%Y-%m-%d"); T = T.sort_values("ts").reset_index(drop=True)
cols = T.columns; c = lambda p: [x for x in cols if x.startswith(p)]
F2 = c("ip_5m_") + c("ip_1h_") + c("ip_24h_")
F3 = F2 + c("user_5m_") + c("user_1h_") + c("user_24h_") + c("subnet_5m_") + c("subnet_1h_") + c("subnet_24h_")
outcome = lambda x: any(k in x for k in ["n_fail", "fail_ratio", "secs_since_last_fail", "succ_after_fail", "is_success"])
SETS = {"F2": F2, "F3": F3, "F3-OB": [x for x in F3 if not outcome(x)]}
tr = T[T.split == "train"].copy(); va = T[T.split == "val"].copy()
va = va[va.ts >= tr.ts.max() + pd.Timedelta(hours=BUF)]

def span(df): return max((df.ts.max() - df.ts.min()).total_seconds() / 86400, 1e-6)
def pick(df, score, b):
    """Ngưỡng nhỏ nhất sao cho số IP-ngày lành tính bị báo mỗi ngày <= b (chỉ dùng validation)."""
    t = df[["day", "src_ip", "label"]].copy(); t["s"] = score
    ben = t[t.label == 0].groupby(["day", "src_ip"]).s.max().sort_values(ascending=False).values
    k = int(np.floor(b * span(df)))
    return float(np.min(score)) if len(ben) <= k else float(np.nextafter(ben[k], np.inf))

slog = FunctionTransformer(lambda x: np.sign(x) * np.log1p(np.abs(x)))
def lgbm(): return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=1, deterministic=True, force_row_wise=True)
models = {}
for n, fs in SETS.items():
    g = lgbm().fit(tr[fs], tr.label)
    l = make_pipeline(slog, StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)).fit(tr[fs], tr.label)
    i = IsolationForest(n_estimators=300, random_state=SEED).fit(tr[fs])
    models[("LightGBM", n)] = lambda X, m=g, fs=fs: m.predict_proba(X[fs])[:, 1]
    models[("LogReg", n)] = lambda X, m=l, fs=fs: m.predict_proba(X[fs])[:, 1]
    models[("IsoForest", n)] = lambda X, m=i, fs=fs: -m.score_samples(X[fs])

ev = pd.read_csv(a.events, parse_dates=["ts"]); ev["success"] = ev.success.astype(np.int8)
lab = M.build_features(M.ensure_cols(ev[["ts", "src_ip", "username", "success"]].copy()), split="none")
lab["ts"] = pd.to_datetime(lab.ts, utc=True); lab["day"] = lab.ts.dt.strftime("%Y-%m-%d"); lab["src_ip"] = lab.src_ip.astype(str)
nd = lab.groupby(["day", "src_ip"]).ngroups; ndays = (lab.ts.max() - lab.ts.min()).total_seconds() / 86400
print(f"Log: {len(lab)} sự kiện, {nd} IP-ngày, {ndays:.2f} ngày")
rows = []
for (mn, fn), f in models.items():
    sv, sl = f(va), f(lab)
    for b in BUDGETS:
        thr = pick(va, sv, b); al = lab[sl >= thr]; k = al.groupby(["day", "src_ip"]).ngroups
        rows.append(dict(model=mn, feat=fn, budget=b, thr=thr, alerted_ipdays=k, frac_ipdays=round(k / nd, 3), per_day=round(k / ndays, 2),
                         alerted_events=len(al), alerted_ips=",".join(sorted(al.src_ip.unique()))))
R = pd.DataFrame(rows); R.to_csv(a.out, index=False)
print(R.drop(columns=["thr"]).to_string()); print("Đã lưu:", a.out)

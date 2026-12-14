# =====================================================================
# TOPIC 4 - Pipeline train + đánh giá bám sát PDF hướng dẫn (bản v5, dữ liệu prj_data_cuoi.zip)
#   E1  ablation feature : 1 cửa sổ -> đa thang -> đa thang + đa thực thể (và ablation theo nhóm feature)
#   E2  recall theo tốc độ tấn công (6 mức)      E3  có nhãn (LightGBM) và không nhãn (Isolation Forest)
#   Kiểm thử chéo Cowrie, phân tích top FP, kiểm tra "dấu vân tay", độ ổn định theo seed, autoencoder (tùy chọn)
# Bản v5 khắc phục các góp ý: (1) bảng chính thức chỉ giữ ô hợp lệ (FP/ngày <= ngân sách), (2) time-to-detect theo CHIẾN DỊCH kèm
# tỉ lệ phát hiện, (3) thêm bộ feature không dùng kết quả đăng nhập + xác minh công thức feature, (4) thử bỏ khoảng đệm 24h,
# (5) tinh chỉnh Isolation Forest, (6) một sổ cái kết quả duy nhất (results_ledger.csv) ghi seed, ngưỡng, FP thực tế, phiên bản.
# Chạy trên Google Colab (CPU): mỗi đoạn "# %%" là một ô (cell).
# =====================================================================

# %% Ô 0: giải nén dữ liệu (chạy 1 lần, sau khi upload prj_data_cuoi.zip vào /content/)
# !unzip -q -o prj_data_cuoi.zip -d /content/
# !pip -q install lightgbm
# !ls /content/prj_data      # phải thấy: tu_sinh_features.csv, e2_features.csv, cowrie_features.csv, loghub_features.csv, tu_sinh_feature_groups.json, 2_tu_sinh.py, results/

# %% Ô 1: nạp thư viện, hằng số và các hàm dùng chung
import warnings, hashlib; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import average_precision_score
import lightgbm as lgb
pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 120)

DATA = "/content/prj_data/"        # thư mục sau khi giải nén prj_data.zip
SEED = 42                          # seed ngẫu nhiên, ghi vào báo cáo để chạy lại được
BUFFER_H = 24                      # khoảng đệm 24 giờ giữa train -> val -> test (PDF: chống rò rỉ do cửa sổ trượt)
BUDGETS = [5, 10, 20]              # ngân sách cảnh báo (FP/ngày) theo PDF
RUN_AUTOENCODER = True             # tùy chọn trong PDF; đặt False nếu muốn bỏ qua
WINDOWS = ["5m", "1h", "24h"]
CODE_VERSION = "v5"
LEDGER = []                        # sổ cái: mọi kết quả đưa vào báo cáo đều được ghi lại ở đây (xem results_ledger.csv)

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()[:10]

def new_lgbm(seed=None):
    """LightGBM xác định (deterministic): một luồng, cùng seed thì cùng kết quả (tránh lệch nhỏ giữa các bảng)."""
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, class_weight="balanced", random_state=SEED if seed is None else seed, verbose=-1,
                              n_jobs=1, deterministic=True, force_row_wise=True)

def log_result(exp, dataset, df_eval, feat, model, budget, thr, r, seed=SEED, note=""):
    """Ghi MỘT kết quả vào sổ cái: tập đánh giá, khoảng thời gian, feature, model, seed, ngưỡng, ngân sách, FP thực tế, các loại recall."""
    LEDGER.append(dict(code_version=CODE_VERSION, experiment=exp, dataset=dataset, period=f"{df_eval.ts.min():%Y-%m-%d %H:%M} -> {df_eval.ts.max():%Y-%m-%d %H:%M}",
                       feature_set=feat, model=model, seed=seed, budget=budget, threshold=thr, fp_day=round(r["fp_day"], 2),
                       hop_le="OK" if round(r["fp_day"], 1) <= budget else "VUOT", recall_macro=r["recall_macro"], recall_micro_ip=r["recall"],
                       recall_event=r["ev_recall"], camp_recall=r["camp_recall"], ttd_median_min=r["ttd_min"], note=note))

def load(name):
    d = pd.read_csv(DATA + name)
    d["ts"] = pd.to_datetime(d.ts, format="mixed", utc=True)
    d["day"] = d.ts.dt.strftime("%Y-%m-%d")
    return d.sort_values("ts").reset_index(drop=True)

# ----- các bộ feature của E1 (mỗi bước chỉ thêm MỘT nhóm; nhóm "chuyển trạng thái" và "lịch sử" tách riêng để kiểm tra) -----
def build_sets(cols):
    c = lambda prefix: [x for x in cols if x.startswith(prefix)]
    ip5 = c("ip_5m_"); ip1h = c("ip_1h_"); ip24 = c("ip_24h_")                    # feature của IP theo từng cửa sổ (7 feature mỗi cửa sổ)
    user_w = c("user_5m_") + c("user_1h_") + c("user_24h_")                       # feature của user theo 3 cửa sổ (8 feature mỗi cửa sổ)
    subn_w = c("subnet_5m_") + c("subnet_1h_") + c("subnet_24h_")                 # feature của subnet /24 theo 3 cửa sổ
    trans = ["is_success", "ip_secs_since_last_fail", "succ_after_fail_ip", "user_secs_since_last_fail", "succ_after_fail_user"]
    hist = ["ip_prior_events", "ip_is_new", "ip_dev_fail_1h_vs_7d", "user_prior_events", "user_is_new", "user_dev_fail_1h_vs_7d"]
    F1 = ip5                                    # 1 cửa sổ (IP, 5 phút)
    F2 = F1 + ip1h + ip24                       # đa thang (IP, 5 phút + 1 giờ + 24 giờ)
    F3 = F2 + user_w + subn_w                   # đa thang + đa thực thể (thêm user và subnet)
    outcome = lambda x: any(k in x for k in ["n_fail", "fail_ratio", "secs_since_last_fail", "succ_after_fail", "is_success"])
    F3OB = [x for x in F3 if not outcome(x)]    # F3 nhưng KHÔNG dùng bất kỳ thông tin nào về kết quả đăng nhập (chỉ tốc độ, nhịp, đa dạng)
    F3T = F3 + trans                            # F3 + nhóm chuyển trạng thái (thành công sau chuỗi thất bại, giây từ lần thất bại gần nhất)
    F4 = F3T + hist                             # F3T + nhóm lịch sử (chỉ để kiểm tra rò rỉ)
    return {"F1 mot cua so": F1, "F2 da thang": F2, "F3 da thang + da thuc the": F3,
            "F3-OB khong dung ket qua dang nhap": F3OB, "F3+T chuyen trang thai": F3T, "F4 (kiem tra) + lich su": F4}

# ----- đo lường -----
def span_days(df):
    """Thời lượng thực của tập đánh giá, tính bằng ngày (tránh coi ngày chỉ có vài giờ là một ngày đầy đủ)."""
    return max((df.ts.max() - df.ts.min()).total_seconds() / 86400, 1e-6)

def pick_threshold(df, score, budget):
    """Ngưỡng NHỎ NHẤT sao cho số IP bình thường bị cảnh báo mỗi ngày <= ngân sách. Chỉ gọi trên VALIDATION."""
    t = df[["day", "src_ip", "label"]].copy(); t["s"] = score
    ben = t[t.label == 0].groupby(["day", "src_ip"]).s.max().sort_values(ascending=False).values   # điểm cao nhất của mỗi IP-ngày bình thường
    k = int(np.floor(budget * span_days(df)))             # số IP-ngày bình thường được phép báo nhầm
    if len(ben) <= k: return float(np.min(score))
    return float(np.nextafter(ben[k], np.inf))

def evaluate(df, score, thr, budget):
    """Alert = một sự kiện có điểm >= ngưỡng.
       FP/ngày   = số IP bình thường bị cảnh báo mỗi ngày (một IP tính một lần mỗi ngày), chia cho thời lượng thực của tập.
       Recall    = tỉ lệ IP TẤN CÔNG có ít nhất một sự kiện bị cảnh báo; recall_macro = trung bình theo từng kịch bản (attack_type).
       Chiến dịch (attack_id): bắt đầu = lần thử đầu tiên của chiến dịch; time-to-detect = từ lần thử đầu tiên đến cảnh báo đầu tiên
       của chiến dịch, tính CHỈ trên chiến dịch được phát hiện. Chiến dịch không được phát hiện KHÔNG bị đổi thành 0: xem camp_recall."""
    t = df[["ts", "day", "src_ip", "label", "attack_id", "attack_type"]].copy(); t["s"] = score; t["alert"] = t.s >= thr
    fp_day = t[(t.label == 0) & t.alert].groupby(["day", "src_ip"]).ngroups / span_days(df)
    a = t[t.label == 1]
    ip = a.groupby("src_ip").agg(det=("alert", "any"), typ=("attack_type", "first"))
    camp = a.groupby("attack_id").agg(det=("alert", "any"), t0=("ts", "min"))
    first_c = a[a.alert].groupby("attack_id").ts.min()
    ttd = ((first_c - camp.loc[first_c.index, "t0"]).dt.total_seconds() / 60) if len(first_c) else pd.Series(dtype=float)
    pk = []                                                # precision@k: mỗi ngày lấy k IP điểm cao nhất, xem bao nhiêu IP thật sự là tấn công
    for _, g in t.groupby("day"):
        if (g.label == 1).any():
            top = g.groupby("src_ip").agg(s=("s", "max"), a=("label", "max")).sort_values("s", ascending=False).head(budget)
            pk.append(top.a.mean())
    bt = ip.groupby("typ").det.mean()
    return dict(recall=float(ip.det.mean()) if len(ip) else np.nan, recall_macro=float(bt.mean()) if len(bt) else np.nan, n_attack_ip=int(len(ip)),
                fp_day=float(fp_day), ev_recall=float(a.alert.mean()) if len(a) else np.nan,
                camp_recall=float(camp.det.mean()) if len(camp) else np.nan, n_camp=int(len(camp)),
                ttd_min=float(ttd.median()) if len(ttd) else np.nan, ttd_p90=float(ttd.quantile(.9)) if len(ttd) else np.nan,
                pr_auc=float(average_precision_score(t.label, t.s)) if t.label.sum() else np.nan,
                p_at_k=float(np.mean(pk)) if pk else np.nan,
                by_type=bt.to_dict(), by_type_n=ip.groupby("typ").size().to_dict())

def show_tbl(R, col, nd=2, valid_only=False):
    """Bảng pivot (model, bộ feature) x ngân sách. valid_only=True: ô vượt ngân sách hiện '—' (không dùng để so sánh)."""
    d = R.assign(v=np.where(R.hop_le == "OK", R[col], np.nan)) if valid_only else R.assign(v=R[col])
    p = d.pivot_table(index=["model", "feat"], columns="budget", values="v", sort=False, dropna=False).round(nd)
    return p.astype(object).where(p.notna(), "—")


# %% Ô 2: đọc dữ liệu, chia theo thời gian có khoảng đệm 24 giờ
T = load("tu_sinh_features.csv"); E2 = load("e2_features.csv"); CW = load("cowrie_features.csv")
SETS = build_sets(T.columns)
DATA_MD5 = {f: md5(DATA + f) for f in ["tu_sinh_features.csv", "e2_features.csv", "cowrie_features.csv", "loghub_features.csv"]}
print("Phiên bản code:", CODE_VERSION, "| mã kiểm tra (md5) của dữ liệu:", DATA_MD5)
print({k: len(v) for k, v in SETS.items()})

tr = T[T.split == "train"].copy(); va = T[T.split == "val"].copy(); te = T[T.split == "test"].copy()   # bỏ các dòng split == "gap"
va = va[va.ts >= tr.ts.max() + pd.Timedelta(hours=BUFFER_H)]       # đệm 24h giữa train và val
te = te[te.ts >= va.ts.max() + pd.Timedelta(hours=BUFFER_H)]       # đệm 24h giữa val và test
for n, d in [("train", tr), ("val", va), ("test", te)]:
    a = d[d.label == 1]
    print(f"{n:5s}: {d.ts.min():%m-%d %H:%M} -> {d.ts.max():%m-%d %H:%M} | {len(d):6d} sự kiện | {span_days(d):.1f} ngày | "
          f"{a.src_ip.nunique():3d} IP tấn công {a.groupby("attack_type").src_ip.nunique().to_dict()} | "
          f"{d[d.label==0].src_ip.nunique()} IP bình thường")

# %% Ô 3: train các model (mỗi model train MỘT lần cho mỗi bộ feature)
slog = FunctionTransformer(lambda x: np.sign(x) * np.log1p(np.abs(x)))     # nén các feature có đuôi dài (số giây, số lần thử)
def fit_models(fs):
    lr  = make_pipeline(slog, StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)).fit(tr[fs], tr.label)
    gb  = new_lgbm().fit(tr[fs], tr.label)
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(tr[fs])          # KHÔNG dùng nhãn
    out = {"LogReg": lambda X, m=lr: m.predict_proba(X[fs])[:, 1],
           "LightGBM": lambda X, m=gb: m.predict_proba(X[fs])[:, 1],
           "IsoForest": lambda X, m=iso: -m.score_samples(X[fs])}
    if RUN_AUTOENCODER:                                                               # tùy chọn: autoencoder học "bình thường" từ sự kiện bình thường
        sc = make_pipeline(slog, StandardScaler()).fit(tr[tr.label == 0][fs])
        ae = MLPRegressor(hidden_layer_sizes=(32, 8, 32), max_iter=60, random_state=SEED).fit(sc.transform(tr[tr.label == 0][fs]), sc.transform(tr[tr.label == 0][fs]))
        out["Autoencoder"] = lambda X, m=ae, s=sc: ((m.predict(s.transform(X[fs])) - s.transform(X[fs])) ** 2).mean(axis=1)
    return out
METHODS = {}
for fsn, fs in SETS.items():
    for mn, f in fit_models(fs).items(): METHODS[f"{mn} | {fsn}"] = f
RULE_COL = {"5m": "ip_5m_n_fail", "1h": "ip_1h_n_fail", "24h": "ip_24h_n_fail"}     # rule fail2ban: N lần thất bại trong T (theo IP)
def tune_rule(budget):
    """Tinh chỉnh T (cửa sổ) trên validation; N (ngưỡng) chọn theo ngân sách FP/ngày."""
    best = None
    for T_, col in RULE_COL.items():
        thr = pick_threshold(va, va[col].values, budget); r = evaluate(va, va[col].values, thr, budget)
        key = (r["recall_macro"], r["ev_recall"])
        if best is None or key > best[0]: best = (key, T_, thr)
    return best[1], best[2]
print("Đã train", len(METHODS), "model/bộ feature")

# %% Ô 4: E1 - ablation feature (ngưỡng chọn trên VALIDATION, giữ cố định để chấm TEST)
rows = []
for b in BUDGETS:
    T_, thr = tune_rule(b); r = evaluate(te, te[RULE_COL[T_]].values, thr, b)
    rows.append(dict(method=f"Rule fail2ban (T={T_}, N>={thr:.0f})", feat="-", model="Rule", budget=b, thr=thr, **r)); log_result("E1", "tu_sinh test", te, "-", f"Rule T={T_}", b, thr, r)
    for name, f in METHODS.items():
        mn, fsn = name.split(" | "); thr = pick_threshold(va, f(va), b); r = evaluate(te, f(te), thr, b)
        rows.append(dict(method=name, feat=fsn, model=mn, budget=b, thr=thr, **r)); log_result("E1", "tu_sinh test", te, fsn, mn, b, thr, r)
R1 = pd.DataFrame(rows); R1["hop_le"] = np.where(R1.fp_day.round(1) <= R1.budget, "OK", "VUOT")      # so sánh sau khi làm tròn 1 chữ số thập phân
print("=== E1, BẢNG CHÍNH THỨC: recall macro trên test, CHỈ ô HỢP LỆ (FP/ngày thực tế <= ngân sách; '—' = vượt ngân sách, không so sánh) ===\n", show_tbl(R1, "recall_macro", valid_only=True))
print("\n=== E1, bảng đầy đủ: recall macro (kể cả ô vượt ngân sách, chỉ để tham khảo) ===\n", show_tbl(R1, "recall_macro"))
print("\n=== FP/ngày thực tế trên test (ngưỡng đã chọn trên validation) ===\n", show_tbl(R1, "fp_day", 1))
print("\n=== Recall gộp (micro, mức IP) ===\n", show_tbl(R1, "recall"))
print("\n=== Recall mức SỰ KIỆN (tỉ lệ sự kiện tấn công bị cảnh báo) ===\n", show_tbl(R1, "ev_recall"))
print("\n=== PR-AUC (mức sự kiện) ===\n", show_tbl(R1, "pr_auc").iloc[:, 0])
print("\n=== precision@k (k = ngân sách) ===\n", show_tbl(R1, "p_at_k"))
print("\n=== CHIẾN DỊCH: tỉ lệ chiến dịch được phát hiện (camp_recall) ===\n", show_tbl(R1, "camp_recall"))
print("\n=== time-to-detect theo chiến dịch, trung vị (phút), chỉ tính chiến dịch được phát hiện ('—' = không có chiến dịch nào được phát hiện) ===\n", show_tbl(R1, "ttd_min", 1))
bt = []
for _, r in R1[R1.budget == 10].iterrows():
    bt.append({"method": r.method if r.model == "Rule" else f"{r.model} | {r.feat}", **{k: round(v, 2) for k, v in r.by_type.items()}, "FP/ngay": round(r.fp_day, 1), "hop_le": r.hop_le})
print("\n=== E1, Bảng 2: recall theo KỊCH BẢN tấn công (ngân sách 10 FP/ngày; chỉ so sánh các dòng hop_le = OK) ===\n", pd.DataFrame(bt).set_index("method"))
print("(số IP tấn công mỗi kịch bản trong test:", R1.iloc[0].by_type_n, ")")
R1.drop(columns=["by_type", "by_type_n"]).to_csv("e1_results.csv", index=False)
pd.DataFrame(bt).set_index("method").to_csv("e1_by_scenario_budget10.csv")

# %% Ô 5: E2 - recall theo tốc độ tấn công (1/min ... 1/60min); model, feature và NGƯỠNG giữ cố định (ngưỡng chọn trên validation)
LEVELS = ["1/min", "1/5min", "1/10min", "1/20min", "1/30min", "1/60min"]
E2_FS = ["F1 mot cua so", "F2 da thang", "F3 da thang + da thuc the", "F3-OB khong dung ket qua dang nhap", "F3+T chuyen trang thai"]
E2_METHODS = {n: f for n, f in METHODS.items() if n.split(" | ")[1] in E2_FS}
DL = {L: E2[(E2.label == 0) | (E2.rate_level == L)] for L in LEVELS}           # mỗi mức: toàn bộ nền bình thường + 40 IP tấn công của mức đó
res2, ttd2 = {}, {}
for b in BUDGETS:
    T_, thr = tune_rule(b); sel = {f"Rule fail2ban (T={T_})": (lambda X, c=RULE_COL[T_]: X[c].values, thr)}
    for n, f in E2_METHODS.items(): sel[n] = (f, pick_threshold(va, f(va), b))
    rec, tt, fp = {}, {}, {}
    for n, (f, thr) in sel.items():
        rr = [evaluate(DL[L], f(DL[L]), thr, b) for L in LEVELS]
        for L, x in zip(LEVELS, rr): log_result("E2", f"e2 {L}", DL[L], n.split(" | ")[-1] if " | " in n else "-", n.split(" | ")[0], b, thr, x)
        rec[n] = [x["recall_macro"] for x in rr]; tt[n] = [x["ttd_min"] for x in rr]; fp[n] = rr[0]["fp_day"]
    res2[b] = pd.DataFrame(rec, index=LEVELS).T.round(2); res2[b]["FP/ngày"] = pd.Series(fp).round(1); res2[b]["Hợp lệ?"] = np.where(res2[b]["FP/ngày"] <= b, "OK", "VƯỢT")
    ttd2[b] = pd.DataFrame(tt, index=LEVELS).T.round(1)
    print(f"\n=== E2, ngân sách {b} FP/ngày: recall theo tốc độ (240 IP tấn công, 40 mỗi mức; nền bình thường {span_days(E2):.0f} ngày). Chỉ so sánh dòng Hợp lệ? = OK ===\n", res2[b])
    print(f"--- time-to-detect theo chiến dịch, trung vị (phút), ngân sách {b} (NaN = không có chiến dịch nào được phát hiện, KHÔNG phải 0) ---\n", ttd2[b])
import matplotlib.pyplot as plt
BP = 10
def draw(valid_only, fname):
    plt.figure(figsize=(9, 5.5))
    for n in res2[BP].index:
        ok_ = res2[BP].loc[n, "Hợp lệ?"] == "OK"
        if valid_only and not ok_: continue
        plt.plot(range(1, 7), res2[BP].loc[n].iloc[:6].astype(float).values, marker="o", linestyle="-" if ok_ else "--", label=n)
    plt.xticks(range(1, 7), LEVELS); plt.xlabel("Tốc độ tấn công (chậm dần sang phải)"); plt.ylabel("Recall (mức IP tấn công)"); plt.ylim(-0.03, 1.05)
    plt.title(f"E2: recall theo tốc độ (ngân sách {BP} FP/ngày) - " + ("chỉ phương pháp HỢP LỆ" if valid_only else "nét đứt = vượt ngân sách"), fontsize=9)
    plt.legend(fontsize=6); plt.grid(alpha=.3); plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.show()
draw(True, "e2_recall_curve.png"); draw(False, "e2_recall_curve_all.png")
for b_, tb in res2.items(): tb.to_csv(f"e2_recall_budget{b_}.csv")
for b_, tb in ttd2.items(): tb.to_csv(f"e2_time_to_detect_budget{b_}.csv")

# %% Ô 6: E3 - có nhãn (LightGBM) và không nhãn (Isolation Forest) trên cùng feature đa thang
e3 = []
for fsn in ["F2 da thang", "F3 da thang + da thuc the"]:
    for b in BUDGETS:
        g = R1[(R1.feat == fsn) & (R1.budget == b)].set_index("model")
        e3.append(dict(feature=fsn, budget=b, LightGBM=g.loc["LightGBM", "recall_macro"], IsoForest=g.loc["IsoForest", "recall_macro"],
                       chenh_lech=round(g.loc["LightGBM", "recall_macro"] - g.loc["IsoForest", "recall_macro"], 2),
                       fp_LGBM=round(g.loc["LightGBM", "fp_day"], 1), fp_IF=round(g.loc["IsoForest", "fp_day"], 1),
                       hop_le=("OK" if (g.loc["LightGBM", "hop_le"] == "OK" and g.loc["IsoForest", "hop_le"] == "OK") else "co ô vượt ngân sách")))
print("=== E3: chênh lệch recall (LightGBM trừ Isolation Forest) ở cùng FP/ngày ===\n", pd.DataFrame(e3).round(2))
pd.DataFrame(e3).to_csv("e3_results.csv", index=False)

# %% Ô 7: kiểm thử chéo bằng honeypot Cowrie (KẾT QUẢ CHÍNH của báo cáo, không phải phần phụ)
# Nhãn: mọi sự kiện Cowrie được coi là tấn công (label_source = honeypot_all_malicious) vì honeypot không có người dùng hợp lệ => chỉ đo được recall, không đo được FP.
# Đối tượng đánh giá: mỗi IP là một chiến dịch (attack_id). spray_like thường dùng nhiều username hơn bruteforce_like; quy tắc chính xác do người phụ trách dữ liệu quyết định.
# Không có IP nào vừa bình thường vừa đáng ngờ trong Cowrie (tất cả đều là tấn công). Ngưỡng lấy từ validation của dữ liệu tự sinh, giữ cố định.
cw = []
for b in BUDGETS:
    for n in [m for m in METHODS if m.split(" | ")[1] in E2_FS and m.split(" | ")[0] in ("LightGBM", "LogReg", "IsoForest")]:
        f = METHODS[n]; thr = pick_threshold(va, f(va), b)
        t = CW.assign(s=f(CW)); t["alert"] = t.s >= thr
        per_ip = t.groupby("src_ip").agg(det=("alert", "any"), typ=("attack_type", "first"))
        rt = R1[(R1.method == n) & (R1.budget == b)].iloc[0]
        cw.append(dict(method=n, budget=b, recall_IP=per_ip.det.mean(), recall_event=t.alert.mean(), recall_event_that_bai=t[t.success == 0].alert.mean(),
                       bf_like=per_ip[per_ip.typ == "honeypot_bruteforce_like"].det.mean(), spray_like=per_ip[per_ip.typ == "honeypot_spray_like"].det.mean(),
                       recall_test_tu_sinh=rt.recall_macro, fp_test_tu_sinh=rt.fp_day, hop_le_test=rt.hop_le))
        LEDGER.append(dict(code_version=CODE_VERSION, experiment="Cowrie", dataset="cowrie", period=f"{CW.ts.min():%Y-%m-%d} -> {CW.ts.max():%Y-%m-%d}", feature_set=n.split(" | ")[1],
                           model=n.split(" | ")[0], seed=SEED, budget=b, threshold=thr, fp_day=np.nan, hop_le="khong do duoc FP", recall_macro=np.nan, recall_micro_ip=per_ip.det.mean(),
                           recall_event=t.alert.mean(), camp_recall=per_ip.det.mean(), ttd_median_min=np.nan, note="chi co recall; moi su kien la tan cong"))
CW_R = pd.DataFrame(cw); CW_R["tut_giam"] = (CW_R.recall_test_tu_sinh - CW_R.recall_IP).round(2)
print("=== Cowrie (tấn công thật, 544 IP): recall theo IP / theo sự kiện / chỉ sự kiện THẤT BẠI, so với recall trên test tự sinh ===\n", CW_R.round(2).to_string(index=False))
print(f"\nLưu ý: honeypot chấp nhận đăng nhập nên {CW.success.mean():.0%} sự kiện Cowrie có success = 1 (dữ liệu tự sinh chỉ {T[T.label==1].success.mean():.1%}). "
      "Cột recall_event_that_bai chỉ xét các sự kiện thất bại để giảm ảnh hưởng của khác biệt ngữ nghĩa này.")
CW_R.to_csv("cowrie_cross_test.csv", index=False)

# %% Ô 8: phân tích lỗi - các IP bình thường bị cảnh báo nhiều nhất (top FP) để KIỂM TRA THỦ CÔNG
BEST, bb = "LightGBM | F3 da thang + da thuc the", 10
f = METHODS[BEST]; thr = pick_threshold(va, f(va), bb)
for name, d in [("test tự sinh", te), ("E2", E2)]:
    t = d.assign(s=f(d)); b0 = t[t.label == 0]
    fp = (b0.groupby(["day", "src_ip"]).agg(score=("s", "max"), su_kien=("s", "size"), fail_24h=("ip_24h_n_fail", "max"), distinct_user_24h=("ip_24h_n_distinct_user", "max"),
                                           ti_le_thanh_cong=("success", "mean")).reset_index().sort_values("score", ascending=False).head(10))
    print(f"\n=== Top 10 IP-ngày bình thường có điểm cao nhất ({name}); ngưỡng = {thr:.4g} ===\n", fp.round(2).to_string(index=False))
fp_all = pd.concat([te.assign(s=f(te)), E2.assign(s=f(E2))]); fp_all = fp_all[fp_all.label == 0]
fp_all[fp_all.s >= thr].groupby("src_ip").agg(ngay=("day", "nunique"), score_max=("s", "max"), fail_24h_max=("ip_24h_n_fail", "max")).sort_values("score_max", ascending=False).to_csv("top_fp_can_kiem_tra.csv")

# %% Ô 9: kiểm tra rò rỉ nhãn và "dấu vân tay" của dữ liệu tự sinh (rủi ro số 1 trong PDF)
from sklearn.metrics import roc_auc_score
# (a) Xác minh công thức feature: tính lại n_attempts và n_fail từ sự kiện thô (ts, IP/user, success) với cửa sổ [t - w, t], CHỈ dùng quá khứ
def verify(df, ent_col, prefix, w_s):
    d = df.sort_values([ent_col, "ts"]).reset_index(drop=True); t = d.ts.astype("int64").values / 1e9
    fail = (1 - d.success.values).astype(int); a_ = np.zeros(len(d)); f_ = np.zeros(len(d))
    for _, idx in d.groupby(ent_col).indices.items():
        tt = t[idx]; cf = np.concatenate([[0], np.cumsum(fail[idx])]); lo = np.searchsorted(tt, tt - w_s, side="left"); hi = np.arange(len(idx)) + 1
        a_[idx] = hi - lo; f_[idx] = cf[hi] - cf[lo]
    return float((np.abs(a_ - d[f"{prefix}_n_attempts"].values) < 1e-9).mean()), float((np.abs(f_ - d[f"{prefix}_n_fail"].values) < 1e-9).mean())
VER = []
for ent, col in [("ip", "src_ip"), ("user", "username")]:
    for w, ws in [("5m", 300), ("1h", 3600), ("24h", 86400)]:
        pa, pf = verify(T, col, f"{ent}_{w}", ws); VER.append(dict(feature=f"{ent}_{w}", khop_n_attempts=pa, khop_n_fail=pf))
VER = pd.DataFrame(VER); print("=== Xác minh công thức feature (tỉ lệ dòng khớp khi tính lại từ sự kiện thô, chỉ dùng quá khứ) ===\n", VER.round(4).to_string(index=False)); VER.to_csv("feature_verification.csv", index=False)
# (b) AUC của TỪNG feature đơn lẻ trên test: feature nào suy ra nhãn gần trực tiếp?
AUCS = pd.Series({c: roc_auc_score(te.label, te[c]) for c in SETS["F4 (kiem tra) + lich su"]}); AUCS = (AUCS - 0.5).abs().sort_values(ascending=False) + 0.5
print("\nTop 12 feature có AUC đơn lẻ cao nhất trên test (1.0 = tách hoàn hảo):\n", AUCS.head(12).round(3).to_string()); AUCS.to_csv("feature_auc.csv", header=["auc"])
SC_ROWS = [dict(item="AUC cao nhat cua mot feature don le", value=float(AUCS.iloc[0]))]
mx_b = te[te.label == 0].groupby("src_ip").ip_24h_fail_ratio.max(); mx_a = te[te.label == 1].groupby("src_ip").ip_24h_fail_ratio.max()
print(f"Tỉ lệ IP có ip_24h_fail_ratio tối đa = 1.0: IP bình thường {np.mean(mx_b >= .999):.1%} | IP tấn công {np.mean(mx_a >= .999):.1%}")
SC_ROWS += [dict(item="IP binh thuong co fail_ratio_24h = 1", value=float(np.mean(mx_b >= .999))), dict(item="IP tan cong co fail_ratio_24h = 1", value=float(np.mean(mx_a >= .999)))]
# (c) Loại dần các feature nghi vấn rồi đo lại (LightGBM, test tự sinh và Cowrie, ngân sách 10)
def lg_eval(fs, name, b=10):
    m = new_lgbm().fit(tr[fs], tr.label); f = lambda X: m.predict_proba(X[fs])[:, 1]; thr = pick_threshold(va, f(va), b)
    r = evaluate(te, f(te), thr, b); t = CW.assign(s=f(CW)); cw_ip = t.assign(a=t.s >= thr).groupby("src_ip").a.any().mean()
    return dict(cau_hinh=name, so_feature=len(fs), recall_macro_test=r["recall_macro"], fp_day=r["fp_day"], recall_IP_cowrie=cw_ip)
CONF = [("F3 (đa thang + đa thực thể)", SETS["F3 da thang + da thuc the"]), ("F3-OB (bỏ MỌI feature về kết quả đăng nhập)", SETS["F3-OB khong dung ket qua dang nhap"]),
        ("F3+T (thêm chuyển trạng thái)", SETS["F3+T chuyen trang thai"]),
        ("F3+T bỏ fail_ratio và is_success", [c for c in SETS["F3+T chuyen trang thai"] if "fail_ratio" not in c and c != "is_success"]),
        ("CHỈ 5 feature chuyển trạng thái", ["is_success", "ip_secs_since_last_fail", "succ_after_fail_ip", "user_secs_since_last_fail", "succ_after_fail_user"])]
SH = pd.DataFrame([lg_eval(fs, n) for n, fs in CONF]); print("\n=== Loại dần feature nghi vấn (LightGBM, ngân sách 10) ===\n", SH.round(2).to_string(index=False)); SH.to_csv("shortcut_ablation.csv", index=False)
SC_ROWS += [dict(item=f"{r.cau_hinh}: recall macro test", value=r.recall_macro_test) for r in SH.itertuples()] + [dict(item=f"{r.cau_hinh}: recall IP Cowrie", value=r.recall_IP_cowrie) for r in SH.itertuples()]
pd.DataFrame(SC_ROWS).to_csv("shortcut_check.csv", index=False)

# %% Ô 10: Loghub (log SSH thật, nhãn yếu theo rule) - chỉ để THAM KHẢO
LH = pd.read_csv(DATA + "loghub_features.csv"); LH["ts"] = pd.to_datetime(LH.ts, format="mixed", utc=True); LH["day"] = LH.ts.dt.strftime("%Y-%m-%d")
LH = LH[LH.split == "test"].sort_values("ts").reset_index(drop=True); LH_ROWS = []
for name in ["LightGBM | F2 da thang", "LightGBM | F3 da thang + da thuc the", "LogReg | F3 da thang + da thuc the"]:
    f = METHODS[name]; thr = pick_threshold(va, f(va), 10); t = LH.assign(s=f(LH)); t["alert"] = t.s >= thr
    ip = t.groupby("src_ip").agg(alert=("alert", "any"), weak=("label", "max"))
    print(f"{name}: IP có nhãn yếu 'tấn công' bị cảnh báo {ip[ip.weak == 1].alert.mean():.0%} ({int((ip.weak == 1).sum())} IP); "
          f"IP 'bình thường hoặc chưa rõ' bị cảnh báo {ip[ip.weak == 0].alert.mean():.0%} ({int((ip.weak == 0).sum())} IP)  [NHÃN YẾU, không phải ground truth: chỉ để tham khảo, KHÔNG dùng để khẳng định recall hay FP thực tế]")
    LH_ROWS.append(dict(method=name, weak_attack_flagged=ip[ip.weak == 1].alert.mean(), n_weak_attack=int((ip.weak == 1).sum()),
                        other_flagged=ip[ip.weak == 0].alert.mean(), n_other=int((ip.weak == 0).sum())))
pd.DataFrame(LH_ROWS).to_csv("loghub_reference.csv", index=False)

# %% Ô 11: E1 (bổ sung) - ablation theo NHÓM feature của PDF: tần suất, thời gian, đa dạng, chuyển trạng thái, lịch sử (LightGBM, ngân sách 10)
import json
GR = json.load(open(DATA + "tu_sinh_feature_groups.json"))["groups_for_ablation"]
FULL = SETS["F4 (kiem tra) + lich su"]
def lgbm_fit(fs, seed=SEED):
    return new_lgbm(seed).fit(tr[fs], tr.label)
def run_fs(fs, name, b=10):
    m = lgbm_fit(fs); f = lambda X: m.predict_proba(X[fs])[:, 1]
    thr = pick_threshold(va, f(va), b); r = evaluate(te, f(te), thr, b); log_result("E1-nhom", "tu_sinh test", te, name, "LightGBM", b, thr, r)
    return dict(cau_hinh=name, so_feature=len(fs), recall_macro=r["recall_macro"], recall_su_kien=r["ev_recall"], fp_day=r["fp_day"], hop_le="OK" if round(r["fp_day"], 1) <= b else "VUOT", **{k: v for k, v in r["by_type"].items()})
ab = [run_fs(FULL, "Đủ 80 feature (F4)")]
for g, cols_ in GR.items():
    ab.append(run_fs([c for c in FULL if c not in cols_], f"Bỏ nhóm {g}"))
for g, cols_ in GR.items():
    ab.append(run_fs([c for c in FULL if c in cols_], f"Chỉ nhóm {g}"))
AB = pd.DataFrame(ab); print("=== E1 bổ sung: ablation theo nhóm feature (LightGBM, ngân sách 10 FP/ngày, test) ===\n", AB.round(2).to_string(index=False)); AB.to_csv("e1_ablation_groups.csv", index=False)

# %% Ô 12: độ ổn định theo seed. LƯU Ý: kết quả chính thức dùng SEED = 42; bảng này là TRUNG BÌNH của 5 seed (0 đến 4) nên có thể khác nhẹ bảng chính
rows = []
for seed in [0, 1, 2, 3, 4]:
    for fsn in ["F1 mot cua so", "F2 da thang", "F3 da thang + da thuc the"]:
        fs = SETS[fsn]; m = lgbm_fit(fs, seed); f = lambda X, m=m, fs=fs: m.predict_proba(X[fs])[:, 1]
        r = evaluate(te, f(te), pick_threshold(va, f(va), 10), 10); rows.append(dict(model="LightGBM", feat=fsn, seed=seed, recall_macro=r["recall_macro"], fp_day=r["fp_day"]))
    iso_ = IsolationForest(n_estimators=300, random_state=seed).fit(tr[SETS["F3 da thang + da thuc the"]]); fs = SETS["F3 da thang + da thuc the"]
    f = lambda X, m=iso_, fs=fs: -m.score_samples(X[fs]); r = evaluate(te, f(te), pick_threshold(va, f(va), 10), 10)
    rows.append(dict(model="IsoForest", feat="F3 da thang + da thuc the", seed=seed, recall_macro=r["recall_macro"], fp_day=r["fp_day"]))
SD = pd.DataFrame(rows).groupby(["model", "feat"]).agg(recall_tb=("recall_macro", "mean"), recall_std=("recall_macro", "std"), fp_tb=("fp_day", "mean"), fp_std=("fp_day", "std")).round(2)
print("=== Độ ổn định theo 5 seed (ngân sách 10 FP/ngày, test) ===\n", SD); SD.to_csv("seeds_stability.csv")

# %% Ô 13: độ nhạy với khoảng đệm 24 giờ (PDF: cửa sổ trượt chồng lấp có thể gây rò rỉ) - LightGBM
g_ = T[T.split == "gap"]; g1 = g_[g_.ts < T[T.split == "val"].ts.min()]; g2 = g_[g_.ts > T[T.split == "val"].ts.max()]
VAR = {"Có đệm 24h (chính thức)": (tr, va), "KHÔNG đệm (gộp dòng gap vào tập liền trước)": (pd.concat([T[T.split == "train"], g1]).sort_values("ts"), pd.concat([T[T.split == "val"], g2]).sort_values("ts"))}
rows = []
for vn, (trn, vl) in VAR.items():
    for fsn in ["F1 mot cua so", "F2 da thang", "F3 da thang + da thuc the"]:
        fs = SETS[fsn]; m = new_lgbm().fit(trn[fs], trn.label); f = lambda X, m=m, fs=fs: m.predict_proba(X[fs])[:, 1]
        for b in BUDGETS:
            thr = pick_threshold(vl, f(vl), b); r = evaluate(te, f(te), thr, b)
            rows.append(dict(cau_hinh=vn, feat=fsn, budget=b, recall_macro=round(r["recall_macro"], 2), fp_day=round(r["fp_day"], 1)))
BUF = pd.DataFrame(rows); print("=== Độ nhạy với khoảng đệm 24 giờ (LightGBM, test) ===\n", BUF.pivot_table(index=["cau_hinh", "feat"], columns="budget", values=["recall_macro", "fp_day"], sort=False).to_string())
BUF.to_csv("buffer_sensitivity.csv", index=False)

# %% Ô 14: E3 bổ sung - Isolation Forest có thật sự yếu, hay do cách chuẩn hóa feature?  (contamination KHÔNG ảnh hưởng vì ngưỡng chọn theo ngân sách FP/ngày)
from sklearn.preprocessing import QuantileTransformer
IF_VAR = {"IF thô (mặc định)": lambda: IsolationForest(n_estimators=300, random_state=SEED),
          "IF + log": lambda: make_pipeline(slog, IsolationForest(n_estimators=300, random_state=SEED)),
          "IF + quantile": lambda: make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=SEED), IsolationForest(n_estimators=300, random_state=SEED)),
          "IF + log + max_features 0.5": lambda: make_pipeline(slog, IsolationForest(n_estimators=300, max_features=0.5, random_state=SEED))}
rows = []
for fsn in ["F2 da thang", "F3 da thang + da thuc the"]:
    fs = SETS[fsn]
    for vn, mk in IF_VAR.items():
        m = mk().fit(tr[fs]); f = lambda X, m=m, fs=fs: -m.score_samples(X[fs])
        for b in BUDGETS:
            thr = pick_threshold(va, f(va), b); rv = evaluate(va, f(va), thr, b); r = evaluate(te, f(te), thr, b); log_result("E3-IF", "tu_sinh test", te, fsn, vn, b, thr, r)
            rows.append(dict(feat=fsn, bien_the=vn, budget=b, recall_val=round(rv["recall_macro"], 2), recall_macro=round(r["recall_macro"], 2), fp_day=round(r["fp_day"], 1), hop_le="OK" if round(r["fp_day"], 1) <= b else "VUOT"))
IFR = pd.DataFrame(rows); print("=== Isolation Forest: ảnh hưởng của chuẩn hóa feature (recall_val = trên VALIDATION dùng để chọn biến thể; recall_macro = TEST) ===\n", IFR.pivot_table(index=["feat", "bien_the"], columns="budget", values=["recall_val", "recall_macro", "fp_day"], sort=False).to_string())
IFR.to_csv("e3_isoforest_tuning.csv", index=False)
# Chọn biến thể TỐT NHẤT TRÊN VALIDATION (không chọn theo test), rồi so với LightGBM ở cùng ngân sách
sel = IFR.loc[IFR.groupby(["feat", "budget"]).recall_val.idxmax()]
E3T = []
for r in sel.itertuples():
    g = R1[(R1.feat == r.feat) & (R1.budget == r.budget) & (R1.model == "LightGBM")].iloc[0]
    E3T.append(dict(feat=r.feat, budget=r.budget, bien_the_chon_tren_validation=r.bien_the, IF_recall=r.recall_macro, IF_fp=r.fp_day, LightGBM_recall=round(g.recall_macro, 2), LightGBM_fp=round(g.fp_day, 1),
                    chenh_lech=round(g.recall_macro - r.recall_macro, 2), hop_le="OK" if (r.hop_le == "OK" and g.hop_le == "OK") else "co ô vượt ngân sách"))
E3T = pd.DataFrame(E3T); print("\n=== E3 sau khi tinh chỉnh Isolation Forest (biến thể chọn trên validation) ===\n", E3T.to_string(index=False)); E3T.to_csv("e3_tuned.csv", index=False)

# %% Ô 15: lưu sổ cái kết quả (mọi bảng trong báo cáo phải lấy từ đây hoặc từ các CSV cùng lần chạy)
pd.DataFrame(LEDGER).to_csv("results_ledger.csv", index=False)
print("Đã lưu results_ledger.csv:", len(LEDGER), "dòng | phiên bản code", CODE_VERSION, "| seed chính thức", SEED, "| md5 dữ liệu", DATA_MD5)

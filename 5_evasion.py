# Sinh lại bộ evasion (mô tả ở mục 4.7d của báo cáo): 30 ngày nền benign (seed 4343), 30 chiến dịch mỗi điều kiện, 20 lần thử mỗi chiến dịch.
#  (i) chậm: 1 lần/60 phút, 2, 4, 8, 24 giờ, từ một IP mới;  (ii) IP rotation: mỗi lần thử từ một IP mới (khác /24), cùng một username, 1/10 phút và 1/60 phút.
# Chạy: python 5_evasion.py --outdir out_evasion   -> out_evasion/evasion_features.csv (cột điều kiện = rate_level)
import importlib.util, os, argparse, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tsinh", os.path.join(here, "2_tu_sinh.py")); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

CONDS = [("slow_1/60min", 3600, False), ("slow_1/2h", 7200, False), ("slow_1/4h", 14400, False), ("slow_1/8h", 28800, False), ("slow_1/24h", 86400, False),
         ("rot_1/10min", 600, True), ("rot_1/60min", 3600, True)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=4343); ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--users", type=int, default=300); ap.add_argument("--campaigns", type=int, default=30); ap.add_argument("--attempts", type=int, default=20)
    ap.add_argument("--outdir", default="out_evasion"); a = ap.parse_args()
    G = M.Gen(a.seed); r = G.rng; span = a.days * 86400.0
    bg_rows, users = G.background(0, span, a.users)
    rows = [(t, ip, u, s, p, 0, "benign", -1, "", np.nan, "") for t, ip, u, s, p in bg_rows]
    for cname, gap, rotate in CONDS:
        for j in range(a.campaigns):
            tool = M.TOOLS[int(r.integers(len(M.TOOLS)))]; pw = list(r.permutation(M.COMMON_PWDS))
            user = str(r.choice(users)) if r.random() < 0.5 else str(r.choice(M.ATTACK_USERS))
            t = np.cumsum(G.gaps(gap, a.attempts, tool)); dur = float(t[-1])
            ips = [G.ip() for _ in range(a.attempts)] if rotate else [G.ip()] * a.attempts
            start = r.uniform(30, max(span - dur - 60, 31)); aid = G.next_attack_id; G.next_attack_id += 1
            for i in range(a.attempts):
                rows.append((start + float(t[i]), ips[i], user, 0, pw[i % len(pw)], 1, "evasion", aid, tool, 3600.0 / gap, cname))
    df = pd.DataFrame(rows, columns=["t", "src_ip", "username", "success", "password", "label", "attack_type", "attack_id", "tool_profile", "rate_per_hour", "rate_level"])
    df["ts"] = pd.Timestamp("2024-03-01") + pd.to_timedelta(df.pop("t"), unit="s"); df["success"] = df["success"].astype(np.int8); df["label_source"] = "ground_truth"
    df = df[["ts"] + [c for c in df.columns if c != "ts"]]
    feat = M.build_features(M.ensure_cols(df).sort_values("ts", kind="mergesort").reset_index(drop=True), split="time")
    os.makedirs(a.outdir, exist_ok=True); feat.to_csv(os.path.join(a.outdir, "evasion_features.csv"), index=False, float_format="%.6g")
    print("xong:", len(feat), "sự kiện;", feat[feat.label == 1].groupby("rate_level").attack_id.nunique().to_dict())

if __name__ == "__main__":
    main()

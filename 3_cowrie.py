# ============================================================================
# CORE (dung chung, da nhung san vao file nay de file chay doc lap)
# Yeu cau: Python 3.9+ tren Windows, chi can:  pip install numpy pandas
# ============================================================================
import sys, os, re, io, gzip, json, math, time, zipfile, tarfile, argparse, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

try:  # tranh loi font console Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WINDOWS = {"5m": 300, "1h": 3600, "24h": 86400}   # giay
ENTITIES = ["ip", "user", "subnet"]
N_SUCC_AFTER_FAIL = 3          # "dang nhap thanh cong sau >= N that bai"
NEVER_SEEN_SECS = 7 * 86400    # gia tri dien khi chua tung co that bai truoc do
SEED_DEFAULT = 42
META_COLS = ["ts", "src_ip", "username", "label", "attack_type", "attack_id",
             "tool_profile", "rate_per_hour", "rate_level", "split", "label_source"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def subnet24(ip):
    if ":" in ip:                                   # IPv6 -> lay 48 bit dau
        return ":".join(ip.split(":")[:3]) + "::/48"
    p = ip.rsplit(".", 1)
    return p[0] + ".0/24" if len(p) == 2 else ip


def download(url, dest, what=""):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        log("Da co san:", dest)
        return dest
    log("Dang tai", what or url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total:
                print(f"\r   {got/1e6:.1f}/{total/1e6:.1f} MB", end="", flush=True)
        print()
    return dest


# ---------------------------------------------------------------------------
# FEATURE ENGINEERING  (event-level, cua so truot 5m/1h/24h, 3 thuc the)
# ---------------------------------------------------------------------------
def _cum(x):
    return np.concatenate([[0], np.cumsum(x, dtype=np.float64)])


def _distinct_counts(gid, val, lo):
    """So gia tri khac nhau trong cua so [lo[i], i] cua nhom (mang da sort theo nhom, thoi gian)."""
    n = len(gid)
    out = np.zeros(n, dtype=np.int32)
    gl, vl, ll = gid.tolist(), val.tolist(), lo.tolist()
    cnt, l, cur = {}, 0, -1
    for i in range(n):
        g = gl[i]
        if g != cur:
            cnt, l, cur = {}, i, g
        v = vl[i]
        cnt[v] = cnt.get(v, 0) + 1
        li = ll[i]
        while l < li:
            u = vl[l]
            c = cnt[u] - 1
            if c:
                cnt[u] = c
            else:
                del cnt[u]
            l += 1
        out[i] = len(cnt)
    return out


def build_features(ev, split="time", buffer_hours=24.0):
    """ev: DataFrame [ts(datetime64 UTC naive), src_ip, username, success(0/1), label, attack_type, ...]
    Moi dong ket qua = 1 su kien dang nhap + feature tinh tu qua khu (cua so truot, KHONG nhin tuong lai)."""
    ev = ev.sort_values("ts", kind="mergesort").reset_index(drop=True)
    n = len(ev)
    if n == 0:
        raise SystemExit("Khong co su kien nao de tinh feature.")
    t_ms = ((ev["ts"] - ev["ts"].iloc[0]).dt.total_seconds() * 1000).round().astype(np.int64).to_numpy()
    span_ms = int(t_ms[-1]) + 1
    BIG = np.int64(span_ms + 8 * 86400 * 1000 + 1)
    succ = ev["success"].to_numpy(np.int8)
    fail = (1 - succ).astype(np.int8)
    subnet = ev["src_ip"].map(subnet24)
    codes = {
        "ip": pd.factorize(ev["src_ip"])[0].astype(np.int64),
        "user": pd.factorize(ev["username"])[0].astype(np.int64),
        "subnet": pd.factorize(subnet)[0].astype(np.int64),
    }
    pairs = {"ip": [("user", "n_distinct_user")],
             "user": [("ip", "n_distinct_ip"), ("subnet", "n_distinct_subnet")],
             "subnet": [("ip", "n_distinct_ip"), ("user", "n_distinct_user")]}
    F = {}
    idx = np.arange(n)
    hours_elapsed = t_ms / 3.6e6

    for ent in ENTITIES:
        gid = codes[ent]
        order = np.argsort(gid, kind="stable")          # da sort theo thoi gian truoc do
        g, t, f = gid[order], t_ms[order], fail[order]
        key = g * BIG + t
        same = np.r_[False, g[1:] == g[:-1]]
        iat = np.where(same, t - np.r_[0, t[:-1]], -1)  # ms
        valid = (iat >= 0)
        gstart = np.searchsorted(g, g, side="left")
        cf = _cum(f)
        local = {}
        los = {}
        for wn, w in list(WINDOWS.items()) + [("7d", 7 * 86400)]:
            lo = np.searchsorted(key, key - w * 1000, side="left")
            hi = idx + 1
            los[wn] = lo
            nat = (hi - lo).astype(np.float64)
            nf = cf[hi] - cf[lo]
            local[(wn, "n_attempts")] = nat
            local[(wn, "n_fail")] = nf
            if wn == "7d":
                continue
            local[(wn, "fail_ratio")] = nf / np.maximum(nat, 1)
            x = np.minimum(iat, w * 1000) / 1000.0
            c = w / 2.0
            y = np.where(valid, x - c, 0.0)
            nv = _cum(valid.astype(np.float64)); nv = nv[hi] - nv[lo]
            sy = _cum(y); sy = sy[hi] - sy[lo]
            syy = _cum(y * y); syy = syy[hi] - syy[lo]
            nvs = np.maximum(nv, 1)
            my = sy / nvs
            mean = np.where(nv > 0, my + c, float(w))
            var = np.where(nv > 0, np.maximum(syy / nvs - my * my, 0.0), 0.0)
            std = np.sqrt(var)
            local[(wn, "iat_mean")] = mean
            local[(wn, "iat_std")] = std
            local[(wn, "iat_cv")] = std / np.maximum(mean, 1e-6)
            for other, nm in pairs[ent]:
                local[(wn, nm)] = _distinct_counts(g, codes[other][order], lo)
        # thoi gian tu lan that bai gan nhat truoc do + lich su
        if ent in ("ip", "user"):
            arr = np.where(f == 1, key, -1)
            m = np.maximum.accumulate(arr)
            prev = np.r_[-1, m[:-1]]
            ok = prev >= g * BIG
            tsl = np.where(ok, (t - (prev - g * BIG)) / 1000.0, NEVER_SEEN_SECS)
            F[f"{ent}_secs_since_last_fail"] = (tsl, order)
            prior = (idx - gstart).astype(np.float64)
            F[f"{ent}_prior_events"] = (prior, order)
            F[f"{ent}_is_new"] = ((prior == 0).astype(np.float64), order)
            he = np.maximum(1.0, np.minimum(168.0, hours_elapsed[order] - 1.0))
            hist_rate = (local[("7d", "n_fail")] - local[("1h", "n_fail")]) / he
            F[f"{ent}_dev_fail_1h_vs_7d"] = (local[("1h", "n_fail")] - hist_rate, order)
        for (wn, nm), arr_ in local.items():
            if wn == "7d":
                continue
            F[f"{ent}_{wn}_{nm}"] = (arr_, order)

    out = ev[[c for c in ev.columns if c != "password"]].copy()
    out["success"] = succ
    for name, (arr_, order) in F.items():
        full = np.empty(n, dtype=np.float64)
        full[order] = arr_
        out[name] = full
    out["is_success"] = succ
    out["succ_after_fail_ip"] = ((succ == 1) & (out["ip_1h_n_fail"] >= N_SUCC_AFTER_FAIL)).astype(np.int8)
    out["succ_after_fail_user"] = ((succ == 1) & (out["user_1h_n_fail"] >= N_SUCC_AFTER_FAIL)).astype(np.int8)

    # chia theo thoi gian 60/20/20 + khoang dem
    if split == "time":
        b1, b2 = 0.6 * span_ms, 0.8 * span_ms
        buf = min(buffer_hours * 3.6e6, 0.05 * span_ms)
        sp = np.full(n, "test", dtype=object)
        sp[t_ms < b2 + buf] = "gap"
        sp[t_ms < b2] = "val"
        sp[t_ms < b1 + buf] = "gap"
        sp[t_ms < b1] = "train"
        out["split"] = sp
        log(f"Chia thoi gian 60/20/20, khoang dem {buf/3.6e6:.1f} gio (dong 'gap' khong dung de train/test)")
    else:
        out["split"] = "test"
    for c in out.columns:
        if c.endswith(("n_attempts", "n_fail", "n_distinct_user", "n_distinct_ip", "n_distinct_subnet", "prior_events")):
            out[c] = out[c].astype(np.int32)
        elif out[c].dtype == np.float64:
            out[c] = out[c].astype(np.float32)
    return out


def feature_groups(columns):
    cols = list(columns)
    feats = [c for c in cols if c not in META_COLS and c != "success"]
    g = {"frequency": [], "timing": [], "diversity": [], "transition": [], "history": []}
    for c in feats:
        if c.endswith(("_n_attempts", "_n_fail", "_fail_ratio")):
            g["frequency"].append(c)
        elif c.endswith(("_iat_mean", "_iat_std", "_iat_cv")):
            g["timing"].append(c)
        elif "_n_distinct_" in c:
            g["diversity"].append(c)
        elif c.startswith("succ_after_fail") or c == "is_success" or c.endswith("secs_since_last_fail"):
            g["transition"].append(c)
        else:
            g["history"].append(c)
    A = [c for c in feats if c.startswith("ip_5m_")] + ["is_success"]
    B = [c for c in feats if c.startswith("ip_") or c in ("is_success", "succ_after_fail_ip")]
    return {
        "meta_columns_not_features": [c for c in META_COLS if c in cols] + ["success"],
        "groups_for_ablation": g,
        "feature_sets": {
            "A_single_window (ip, 5m)": A,
            "B_multi_window (ip, 5m+1h+24h)": B,
            "C_multi_window_multi_entity (ip+user+subnet)": feats,
        },
    }


def save_outputs(feat, events, outdir, prefix):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    f_csv = outdir / f"{prefix}_features.csv"
    e_csv = outdir / f"{prefix}_events.csv"
    j_json = outdir / f"{prefix}_feature_groups.json"
    feat.to_csv(f_csv, index=False, float_format="%.6g")
    events.to_csv(e_csv, index=False)
    with open(j_json, "w", encoding="utf-8") as f:
        json.dump(feature_groups(feat.columns), f, indent=2, ensure_ascii=False)
    log("XONG. File dung duoc ngay:")
    log("   ", f_csv, f"({len(feat):,} dong, {feat.shape[1]} cot)")
    log("   ", e_csv, "(su kien tho: de tron / kiem tra)")
    log("   ", j_json, "(nhom feature cho ablation + 3 bo feature E1)")
    print()
    print(feat["split"].value_counts().to_string())
    if "attack_type" in feat:
        print()
        print(feat["attack_type"].value_counts().to_string())


def finish(events, outdir, prefix, split="time"):
    events = events.sort_values("ts", kind="mergesort").reset_index(drop=True)
    log(f"{len(events):,} su kien dang nhap, {events['src_ip'].nunique():,} IP, {events['username'].nunique():,} user, "
        f"tu {events['ts'].min()} den {events['ts'].max()}")
    log("Dang tinh feature (cua so 5m/1h/24h x user/IP/subnet)...")
    t0 = time.time()
    feat = build_features(events, split=split)
    log(f"Xong feature trong {time.time()-t0:.1f}s")
    save_outputs(feat, events, outdir, prefix)


def ensure_cols(ev):
    defaults = {"password": "", "label": 0, "attack_type": "benign", "attack_id": -1,
                "tool_profile": "", "rate_per_hour": np.nan, "rate_level": "", "label_source": ""}
    for k, v in defaults.items():
        if k not in ev.columns:
            ev[k] = v
    return ev


# ---------------------------------------------------------------------------
# SINH DU LIEU TONG HOP (dung chung cho "tu sinh" va "E2")
# ---------------------------------------------------------------------------
COMMON_PWDS = """123456 password 12345678 qwerty 123456789 12345 1234 111111 1234567 dragon 123123 baseball abc123 football
monkey letmein 696969 shadow master 666666 qwertyuiop 123321 mustang 1234567890 michael 654321 superman 1qaz2wsx 7777777
121212 000000 qazwsx 123qwe killer trustno1 jordan jennifer zxcvbnm asdfgh hunter buster soccer harley batman andrew
tigger sunshine iloveyou 2000 charlie robert thomas hockey ranger daniel starwars klaster 112233 george computer michelle
jessica pepper 1111 zxcvbn 555555 11111111 131313 freedom 777777 pass maggie 159753 aaaaaa ginger princess joshua cheese
amanda summer love ashley nicole chelsea biteme matthew access yankees 987654321 dallas austin thunder taylor matrix
admin admin123 root toor test test123 guest ubuntu oracle postgres changeme welcome1 P@ssw0rd Passw0rd raspberry
user default support service ftpuser temp123 qwerty123 abc12345 pass123 password1 password123 Admin@123 root123""".split()
ATTACK_USERS = """root admin administrator test guest user ubuntu oracle postgres mysql ftp ftpuser git jenkins tomcat www
www-data nginx apache pi ec2-user centos debian deploy hadoop hdfs nagios zabbix support service backup default demo
dev developer info mail minecraft nobody operator oracle1 odoo samba sftp steam teamspeak ts3 testuser tester vagrant
webmaster weblogic wordpress user1 user2 admin1 test1 test2 sysadmin elastic kafka redis docker ansible""".split()
FIRST = """alice bob carol dave erin frank grace heidi ivan judy ken laura mike nina oscar peggy quinn rita sam tina uma vic
wendy xena yuri zack anna ben cara dan eli fay gus hana ian jade kyle lena max nora owen pia ray sara tom una vera will
xavi yara zane adam beth carl dina evan fiona greg holly igor jill kurt lucy mark nate olga paul rosa seth tara ugo
vince wanda amir bella cody dora emil faye gavin hope ivy jack kira liam mona neil opal pete rhea stan tess uri vera""".split()
TOOLS = ["hydra", "medusa", "ncrack", "custom_py"]
RATE_LEVELS = [("1/min", 60.0), ("1/5min", 12.0), ("1/10min", 6.0), ("1/20min", 3.0), ("1/30min", 2.0), ("1/60min", 1.0)]


def load_background(path, all_events=False):
    """Doc events.csv lam log nen. all_events=True: lay CA su kien that (ke ca IP nghi tan cong theo nhan yeu),
    dat label=0 nhung danh dau attack_type='background_real_suspect' de bao cao FP rieng."""
    bg = pd.read_csv(path, parse_dates=["ts"])
    sus = bg["label"] == 1
    if not all_events:
        bg = bg[~sus]
        sus = sus[~sus] if len(sus) else sus
        bg = bg.assign(bg_type="background_benign")
    else:
        bg = bg.assign(bg_type=np.where(sus, "background_real_suspect", "background_benign"))
    log(f"Log nen: {len(bg):,} su kien ({'tat ca' if all_events else 'chi label==0'}); "
        f"{(bg['bg_type']=='background_real_suspect').sum():,} su kien tu IP nghi tan cong that.")
    return bg[["ts", "src_ip", "username", "success", "bg_type"]]


class Gen:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.used_ips = set()
        self.next_attack_id = 0

    def ip(self):
        r = self.rng
        while True:
            a = int(r.choice([i for i in range(1, 224) if i not in (10, 127, 169, 172, 192, 198, 100, 0)]))
            ip = f"{a}.{r.integers(0,256)}.{r.integers(0,256)}.{r.integers(1,255)}"
            if ip not in self.used_ips:
                self.used_ips.add(ip)
                return ip

    def gaps(self, mean, n, tool):
        r = self.rng
        if tool == "hydra":
            g = mean * (1 + r.normal(0, 0.08, n))
        elif tool == "medusa":
            g = mean * r.lognormal(-0.08, 0.4, n)
        elif tool == "ncrack":
            g = mean * r.gamma(4.0, 0.25, n)
        else:
            g = mean * r.uniform(0.5, 1.5, n)
        return np.maximum(g, 0.2)

    # ---------- nen (benign) ----------
    def background(self, t0, span_s, n_users):
        r = self.rng
        names = list(FIRST)
        users = []
        for i in range(n_users):
            base = names[i % len(names)]
            users.append(base if i < len(names) else f"{base}{i // len(names)}")
        office_ip = self.ip()
        rows = []
        days = int(math.ceil(span_s / 86400.0))
        for i, u in enumerate(users):
            in_office = r.random() < 0.15
            homes = [office_ip] if in_office else [self.ip() for _ in range(1 + int(r.random() < 0.3))]
            rate = r.uniform(2, 9)
            p_typo = r.uniform(0.02, 0.12) if r.random() > 0.08 else r.uniform(0.2, 0.4)   # nguoi hay go sai
            for d in range(days):
                k = r.poisson(rate)
                hrs = np.clip(r.normal(13, 3.5, k), 0, 23.99)
                for h in hrs:
                    ts = d * 86400 + h * 3600
                    if ts >= span_s:
                        continue
                    ip = homes[int(r.integers(len(homes)))]
                    t = ts
                    if r.random() < p_typo:
                        for _ in range(int(r.geometric(0.6)) + (int(r.integers(0, 4)) if p_typo > 0.19 else 0)):
                            rows.append((t, ip, u, 0, "")); t += r.uniform(3, 25)
                    rows.append((t, ip, u, 1, ""))
        # tai khoan tu dong (cron) - nhip rat deu, de gay nhieu cho feature "deu dan"
        for name in ["backup", "monitor"]:
            ip = self.ip()
            t = r.uniform(0, 3600)
            while t < span_s:
                ok = 1 if r.random() > 0.01 else 0
                rows.append((t, ip, name, ok, ""))
                t += 3600 + r.normal(0, 2)
        return rows, users

    # ---------- tan cong ----------
    def attack(self, kind, users, rate_idx=None, n_slow=None):
        """tra ve (events tuong doi tu 0, meta). events: (t, ip, user, success, pwd)"""
        r = self.rng
        tool = TOOLS[int(r.integers(len(TOOLS)))]
        pw = list(r.permutation(COMMON_PWDS))
        ev = []
        meta = {"tool": tool, "rate_per_hour": np.nan, "rate_level": ""}
        valid = users if len(users) else ATTACK_USERS
        if kind == "fast_bf":
            ip = self.ip()
            user = str(r.choice(valid)) if r.random() < 0.4 else str(r.choice(ATTACK_USERS))
            per_min = r.uniform(15, 120)
            n = int(r.integers(60, 300))
            t = np.cumsum(self.gaps(60.0 / per_min, n, tool))
            ev = [(float(t[i]), ip, user, 0, pw[i % len(pw)]) for i in range(n)]
            meta["rate_per_hour"] = per_min * 60
        elif kind == "slow_bf":
            li = int(r.integers(len(RATE_LEVELS))) if rate_idx is None else rate_idx
            lvl, rph = RATE_LEVELS[li]
            ip = self.ip()
            user = str(r.choice(valid)) if r.random() < 0.5 else str(r.choice(ATTACK_USERS))
            n = n_slow or int(r.integers(25, 41))
            t = np.cumsum(self.gaps(3600.0 / rph, n, tool))
            ev = [(float(t[i]), ip, user, 0, pw[i % len(pw)]) for i in range(n)]
            meta["rate_per_hour"], meta["rate_level"] = rph, lvl
        elif kind == "spray":
            ip = self.ip()
            k = int(r.integers(15, 40))
            pool = list(dict.fromkeys(list(valid) + ATTACK_USERS))
            us = [str(x) for x in r.choice(pool, size=k, replace=False)]
            m = int(r.integers(2, 5))
            t = 0.0
            for p in pw[:m]:
                for u in r.permutation(us):
                    t += float(self.gaps(r.uniform(20, 90), 1, tool)[0])
                    ev.append((t, ip, str(u), 0, p))
                t += r.uniform(600, 1800)
        elif kind == "distributed":
            nip = int(r.integers(5, 20))
            if r.random() < 0.5:   # cung subnet /24
                base = self.ip().rsplit(".", 1)[0]
                ips = [f"{base}.{o}" for o in r.choice(np.arange(1, 255), size=nip, replace=False)]
            else:
                ips = [self.ip() for _ in range(nip)]
            user = str(r.choice(valid)) if r.random() < 0.6 else str(r.choice(ATTACK_USERS))
            k = 0
            for ip in ips:
                t = r.uniform(0, 7200)
                ni = int(r.integers(3, 10))
                for g in self.gaps(r.uniform(300, 1200), ni, tool):
                    t += g
                    ev.append((float(t), ip, user, 0, pw[k % len(pw)])); k += 1
            ev.sort()
        elif kind == "succ_after_fail":
            ip = self.ip()
            user = str(r.choice(valid))
            nf = int(r.integers(5, 30))
            per_min = r.uniform(2, 10)
            t = np.cumsum(self.gaps(60.0 / per_min, nf, tool))
            ev = [(float(t[i]), ip, user, 0, pw[i % len(pw)]) for i in range(nf)]
            ev.append((float(t[-1] + r.uniform(1, 5)), ip, user, 1, pw[nf % len(pw)]))
        return ev, meta


def synth_dataset(seed, days, n_users, plan, background=None):
    """plan: list of (kind, count, rate_idx or None, n_slow or None). background: DataFrame cac su kien nen (tuy chon)."""
    G = Gen(seed)
    r = G.rng
    base = pd.Timestamp("2024-03-01 00:00:00")
    if background is not None and len(background):
        bg = background.sort_values("ts")
        base = bg["ts"].iloc[0]
        span_s = (bg["ts"].iloc[-1] - base).total_seconds()
        okb = bg[bg["bg_type"] == "background_benign"]
        users = [u for u in (okb if len(okb) else bg)["username"].value_counts().index[:200]]
        bg_rows = [((ts - base).total_seconds(), ip, u, s, "", bt) for ts, ip, u, s, bt in
                   zip(bg["ts"], bg["src_ip"], bg["username"], bg["success"], bg["bg_type"])]
        G.used_ips.update(bg["src_ip"].unique().tolist())
    else:
        span_s = days * 86400.0
        bg_rows, users = G.background(0, span_s, n_users)
        bg_rows = [r_ + ("benign",) for r_ in bg_rows]
    rows = []   # (t, ip, user, succ, pwd, label, atype, aid, tool, rph, rlevel)
    for t, ip, u, s, p, bt in bg_rows:
        rows.append((t, ip, u, s, p, 0, bt, -1, "", np.nan, ""))
    for kind, count, rate_idx, n_slow in plan:
        for j in range(count):
            ev, meta = G.attack(kind, users, rate_idx=rate_idx, n_slow=n_slow)
            if not ev:
                continue
            dur = ev[-1][0]
            if dur > 0.9 * span_s:                      # cat bot neu qua dai so voi du lieu
                ev = [e for e in ev if e[0] <= 0.9 * span_s]
                dur = ev[-1][0]
            u_ = (j + r.random()) / count               # rai deu theo thoi gian -> train/val/test deu co tan cong
            start = u_ * max(span_s - dur - 60, 1) + 30
            aid = G.next_attack_id; G.next_attack_id += 1
            for t, ip, u, s, p in ev:
                rows.append((start + t, ip, u, s, p, 1, kind, aid, meta["tool"], meta["rate_per_hour"], meta["rate_level"]))
    df = pd.DataFrame(rows, columns=["t", "src_ip", "username", "success", "password", "label", "attack_type",
                                     "attack_id", "tool_profile", "rate_per_hour", "rate_level"])
    df["ts"] = base + pd.to_timedelta(df.pop("t"), unit="s")
    df["success"] = df["success"].astype(np.int8)
    df["label_source"] = "ground_truth"
    df = df[["ts"] + [c for c in df.columns if c != "ts"]]
    return df

# ============================================================================
# HONEYPOT COWRIE -> 1 file CSV dung ngay (tan cong THAT, dung de kiem thu cheo)
# Chay:  python 3_cowrie.py --input duong_dan_den_thu_muc_hoac_file_cowrie
# Tuy chon: --background out_tu_sinh\tu_sinh_events.csv  (tron them dang nhap hop le de do FP)
# ============================================================================
def iter_text_sources(path):
    """sinh ra (ten, dong_van_ban) tu file .json/.log/.gz/.zip hoac ca thu muc."""
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file():
                yield from iter_text_sources(f)
        return
    n = p.name.lower()
    if n.endswith(".zip"):
        with zipfile.ZipFile(p) as z:
            for i in z.namelist():
                if i.endswith("/"):
                    continue
                with z.open(i) as fh:
                    raw = fh.read()
                if i.lower().endswith(".gz"):
                    raw = gzip.decompress(raw)
                yield i, raw.decode("utf-8", "replace")
    elif n.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(p) as tf:
            for m in tf.getmembers():
                if m.isfile():
                    raw = tf.extractfile(m).read()
                    if m.name.lower().endswith(".gz"):
                        raw = gzip.decompress(raw)
                    yield m.name, raw.decode("utf-8", "replace")
    elif n.endswith(".gz"):
        yield p.name, gzip.open(p, "rt", encoding="utf-8", errors="replace").read()
    elif n.endswith((".json", ".jsonl", ".log", ".txt")) or ".json" in n:
        yield p.name, p.read_text(encoding="utf-8", errors="replace")


def _flatten(obj):
    """Duoi phang cau truc long: list / {session_id: [su kien,...]} / su kien phang -> yield dict su kien."""
    if isinstance(obj, dict):
        if "eventid" in obj or "message" in obj:
            yield obj
        else:
            for v in obj.values():
                if isinstance(v, (list, dict)):
                    yield from _flatten(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _flatten(v)


def _records(text):
    t = text.lstrip()
    if t.startswith("[") or t.startswith("{\"") and t.rstrip().endswith("}") and "\n" not in t.strip():
        try:
            yield from _flatten(json.loads(t))          # ca file la 1 JSON (CyberLab: mang cac {session: [events]})
            return
        except Exception:
            pass
    for line in text.splitlines():                      # JSON lines (cowrie.json chuan)
        line = line.strip()
        if "login" not in line.lower():
            continue
        try:
            yield from _flatten(json.loads(line))
        except Exception:
            continue


def read_cowrie(path):
    if not Path(path).exists():
        raise SystemExit("KHONG CO thu muc/file: %s\n-> Ban chua dat du lieu Cowrie vao do. Dang dung thu muc hien tai: %s" % (Path(path).resolve(), Path.cwd()))
    rows, nrec, shown = [], 0, False
    for name, text in iter_text_sources(path):
        for d in _records(text):
            nrec += 1
            if not isinstance(d, dict):
                continue
            eid = str(d.get("eventid", ""))
            msg = str(d.get("message", ""))
            if "login.success" in eid or "login attempt" in msg and "succeeded" in msg:
                s = 1
            elif "login.failed" in eid or "login attempt" in msg and "failed" in msg:
                s = 0
            else:
                continue
            ip = d.get("src_ip") or d.get("src_ip_identifier") or d.get("source_ip") or d.get("srcip") or d.get("peer_ip")
            ts = d.get("timestamp") or d.get("time") or d.get("@timestamp")
            if not ip or not ts:
                if not shown:
                    log("!! Ban ghi login thieu truong src_ip/timestamp, cac khoa co: ", list(d.keys())); shown = True
                continue
            rows.append((ts, ip, str(d.get("username", "")), s, str(d.get("password", ""))))
    if not rows:
        raise SystemExit("Khong tim thay su kien cowrie.login.success/failed trong: %s\n"
                         "-> Kiem tra lai duong dan, hoac gui 3 dong mau cua file cho minh de chinh parser." % path)
    df = pd.DataFrame(rows, columns=["ts", "src_ip", "username", "success", "password"])
    if (df["username"] == "").all():
        log("!! Khong co truong username trong su kien login -> cac feature theo user se vo nghia.")
    if not df["src_ip"].str.contains(r"\.", regex=True).any():
        log("Luu y: IP da bi an danh hoa (hash), khong co dang a.b.c.d -> feature SUBNET /24 se trung voi feature IP.")
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce").dt.tz_convert(None)
    df = df.dropna(subset=["ts"])
    df["success"] = df["success"].astype(np.int8)
    log(f"Cowrie: {len(df):,} su kien login ({(df['success']==0).sum():,} that bai), {df['src_ip'].nunique():,} IP tan cong")
    return df


def main():
    ap = argparse.ArgumentParser(description="Cowrie -> features CSV")
    ap.add_argument("--input", required=True, help="file/thu muc/zip/gz chua cowrie.json")
    ap.add_argument("--url", help="(tuy chon) link tai truc tiep file du lieu; se luu vao data_cowrie\\")
    ap.add_argument("--background", help="events.csv (tu sinh/Loghub): tron them nen de do FP")
    ap.add_argument("--bg-all", action="store_true", help="lay CA su kien nen (dung cho Loghub), khong chi label==0")
    ap.add_argument("--keep-all-days", action="store_true", help="khong loc cac ngay lac")
    ap.add_argument("--outdir", default="out_cowrie")
    a = ap.parse_args()
    path = a.input
    if a.url:
        path = download(a.url, Path("data_cowrie") / Path(a.url.split("?")[0]).name)
    ev = read_cowrie(path)
    if not a.keep_all_days:     # bo cac ngay "lac" (timestamp sai/ngoai khoang): ngay co < 5% so voi trung vi
        daily = ev["ts"].dt.floor("D").value_counts()
        thr = max(5, 0.05 * daily.median())
        bad = daily[daily < thr]
        if len(bad):
            drop = ev["ts"].dt.floor("D").isin(bad.index)
            log(f"Loc ngay lac: bo {int(drop.sum())} su kien o {len(bad)} ngay co qua it du lieu "
                f"({', '.join(str(d.date()) for d in sorted(bad.index))}). Dung --keep-all-days de giu lai.")
            ev = ev[~drop].reset_index(drop=True)
    nu = ev[ev["success"] == 0].groupby("src_ip")["username"].nunique()
    spray_ips = set(nu.index[nu >= 5])
    ev["label"] = np.int8(1)
    ev["attack_type"] = np.where(ev["src_ip"].isin(spray_ips), "honeypot_spray_like", "honeypot_bruteforce_like")
    ev["label_source"] = "honeypot_all_malicious"
    ev["attack_id"] = pd.factorize(ev["src_ip"])[0]
    if a.background:
        bg = load_background(a.background, all_events=a.bg_all).copy()
        bg["label"] = np.int8(0)
        bg["attack_type"] = bg["bg_type"]
        shift = bg["ts"].min() - ev["ts"].min()
        ev["ts"] = ev["ts"] + shift                       # doi truc thoi gian, giu nguyen khoang cach tuong doi
        end = bg["ts"].max()
        if ev["ts"].max() > end:
            log(f"!! Cowrie dai hon nen ({ev['ts'].max()} > {end}); phan sau chi co tan cong, khong co nen hop le.")
        bg["label_source"] = "background_benign"
        ev = pd.concat([ev, bg[["ts", "src_ip", "username", "success", "label", "attack_type", "label_source"]]], ignore_index=True)
        log(f"Da tron {len(bg):,} su kien nen hop le (label=0).")
    else:
        log("Luu y: khong co --background => du lieu chi toan tan cong, chi do duoc RECALL (khong do duoc FP/ngay).")
    finish(ensure_cols(ev), a.outdir, "cowrie", split="test")


if __name__ == "__main__":
    main()

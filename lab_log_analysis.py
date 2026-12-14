#!/usr/bin/env python3
"""Parse a raw sshd auth log, anonymise it, and evaluate counting rules (paper Table 7).
Usage: python3 lab_log_analysis.py ssh_log.txt [year]
Writes lab_events_anonymized.csv (ts, src_ip, username, success) and prints the rule results."""
import re, sys, numpy as np, pandas as pd
path = sys.argv[1]; year = sys.argv[2] if len(sys.argv) > 2 else '2026'
REAL = ['user01', 'user02', 'user03', 'user04']          # existing accounts on the server
rx_f = re.compile(r'^(\w{3}) +(\d+) ([\d:]+) \S+ sshd\[(\d+)\]: Failed password for (?:invalid user )?(\S+) from (\S+) port')
rx_a = re.compile(r'^(\w{3}) +(\d+) ([\d:]+) \S+ sshd\[(\d+)\]: Accepted password for (\S+) from (\S+) port')
rows = []
for l in open(path, errors='replace'):
    for rx, ok in ((rx_f, 0), (rx_a, 1)):
        m = rx.match(l)
        if m:
            rows.append((f"{year} {m[1]} {m[2]} {m[3]}", int(m[4]), m[5], m[6], ok)); break
df = pd.DataFrame(rows, columns=['ts', 'pid', 'user', 'ip', 'success'])
df['ts'] = pd.to_datetime(df.ts, format='%Y %b %d %H:%M:%S')
df = df.sort_values('ts').reset_index(drop=True)
df['fail'] = 1 - df.success; df['day'] = df.ts.dt.date
df['subnet'] = df.ip.str.rsplit('.', n=1).str[0]
# anonymise: IPs -> IP-A.. by event count; non-existent usernames -> unknown_NN
ipmap = {ip: 'IP-' + chr(65 + i) for i, ip in enumerate(df.ip.value_counts().index)}
unk = sorted(u for u in df.user.unique() if u not in REAL)
umap = {**{u: u for u in REAL}, **{u: f'unknown_{i+1:02d}' for i, u in enumerate(unk)}}
df['ipa'] = df.ip.map(ipmap)
df[['ts']].assign(src_ip=df.ipa, username=df.user.map(umap), success=df.success).to_csv('lab_events_anonymized.csv', index=False)
print(len(df), 'events,', int(df.fail.sum()), 'failures,', df.ip.nunique(), 'IPs')

def rolling(keys, win):
    out = np.zeros(len(df))
    for _, g in df.groupby(keys):
        t = g.ts.values; cs = np.cumsum(g.fail.values); j = 0
        for i in range(len(g)):
            while t[i] - t[j] > np.timedelta64(win, 's'): j += 1
            out[g.index[i]] = cs[i] - (cs[j - 1] if j > 0 else 0)
    return out
df['ip1h'] = rolling('ip', 3600); df['ip24h'] = rolling('ip', 86400)
df['user24h'] = rolling('user', 86400); df['sub24h'] = rolling('subnet', 86400)
ndays = df.day.nunique()
def alerts(mask):
    g = df[mask].groupby(['ipa', 'day']).size()
    return len(g), len(g) / ndays, sorted(set(df[mask].ipa))
rules = {'IP failures 1h >= 7': df.ip1h >= 7, 'IP failures 24h >= 18': df.ip24h >= 18,
         'user failures 24h >= 40': df.user24h >= 40, '/24 failures 24h >= 18': df.sub24h >= 18,
         'OR (IP 1h >= 7, /24 24h >= 18)': (df.ip1h >= 7) | (df.sub24h >= 18),
         'OR (IP 24h >= 18, user 24h >= 40)': (df.ip24h >= 18) | (df.user24h >= 40)}
print(f'IP-days in log: {len(df.groupby(["ip","day"]))}, calendar days: {ndays}')
for k, m in rules.items():
    n, per_day, ips = alerts(m); print(f'{k:36s} alerted IP-days={n:3d}  per day={per_day:.1f}  IPs={ips}')

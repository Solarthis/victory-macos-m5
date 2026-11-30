#!/usr/bin/env python3
"""Turns VICTORY_STREAMSTAT lines of a run's log into a table, and a chart.

Usage: streamstat-plot.py LOG [--csv OUT.csv] [--png OUT.png] [--title TEXT]

Reads `streamstat:` lines in both forms: key=value words (this tree) and the
first form (`requests=... | ds submits=... done=... mb=... open=...`), whose
counts per interval become rates. Without --csv the table goes to stdout.
The chart (matplotlib, only if installed) has four panels over run time:
DirectStorage arrivals and completions per second; reads by state and the
title's request count; pool fill (building, instance list) in percent; the
workers' time by phase. SRL state changes are marked on every panel.
"""
import csv
import re
import sys
from datetime import datetime

LINE = re.compile(r'^(\S+Z)\s.*?streamstat: (.*)$')
WORD = re.compile(r'(\w+)=(\S+)')
COLUMNS = [
    't', 'clock', 'requests', 'building', 'building_cap', 'instancelist', 'instancelist_cap',
    'object', 'object_cap', 'srl_state', 'srl_state_s',
    'enq', 'enq_mb', 'enq_st', 'sub', 'auto', 'done', 'done_mb', 'fail', 'abort', 'st_done', 'st_seen',
    'seen_ms', 'seen_max_ms', 'latency_ms', 'latency_max_ms', 'job_max_ms', 'refused', 'other_lane',
    'wait', 'read', 'inflate', 'unpack', 'write', 'guard', 'job', 'cpu',
    'unsub', 'held', 'waiting', 'running', 'st_pend', 'unconsumed', 'oldest_s', 'staged',
]


def number(v):
    try:
        return float(v)
    except ValueError:
        return None


def parse(path):
    rows, last = [], None
    for line in open(path, errors='replace'):
        m = LINE.match(line.strip())
        if not m:
            continue
        clock = datetime.fromisoformat(m[1].replace('Z', '+00:00'))
        body = m[2]
        words = dict(WORD.findall(body))
        row = {'clock': clock.strftime('%H:%M:%S')}
        for pool in ('building', 'instancelist', 'object'):
            if '/' in words.get(pool, ''):
                used, cap = words[pool].split('/')
                row[pool], row[pool + '_cap'] = number(used), number(cap)
        row['requests'] = number(words.get('requests', ''))
        if 'enq' in words:  # key=value form
            for k in COLUMNS:
                if k not in row and k in words:
                    row[k] = words[k] if k == 'srl_state' else number(words[k])
            row['t'] = number(words.get('t', '0'))
        else:  # first form: counts per interval
            dt = (clock - last).total_seconds() if last else 5.0
            ds = body.split('| ds ', 1)[-1]
            first = dict(WORD.findall(ds))
            per_s = lambda k: (number(first.get(k, '0')) or 0) / max(dt, 1e-3)
            row.update(sub=per_s('submits'), done=per_s('done'), fail=per_s('failed'),
                       done_mb=per_s('mb'), staged=number(first.get('staged', '0')),
                       oldest_s=number(first.get('oldest_s', '0')))
            lat = re.search(r'latency_ms avg=([\d.]+) max=([\d.]+)', ds)
            if lat:
                row['latency_ms'], row['latency_max_ms'] = float(lat[1]), float(lat[2])
            q = re.findall(r'held=(\d+),unsubmitted=(\d+),waiting=(\d+),running=(\d+),statuses=(\d+)', ds)
            sums = [sum(int(x[i]) for x in q) for i in range(5)]
            row.update(held=sums[0], unsub=sums[1], waiting=sums[2], running=sums[3], st_pend=sums[4])
            row['t'] = (clock - rows[0]['_clock']).total_seconds() if rows else 0.0
        row['_clock'] = clock
        last = clock
        rows.append(row)
    return rows


def write_csv(rows, out):
    w = csv.DictWriter(out, fieldnames=COLUMNS, extrasaction='ignore')
    w.writeheader()
    for r in rows:
        w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in COLUMNS})


def plot(rows, png, title):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib is not installed: no chart', file=sys.stderr)
        return
    t = [r['t'] for r in rows]
    col = lambda k: [r.get(k) if r.get(k) is not None else float('nan') for r in rows]
    fig, ax = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
    ax[0].plot(t, col('enq'), label='reads enqueued /s', color='#1f77b4')
    ax[0].plot(t, col('done'), label='reads completed /s', color='#d62728')
    ax[0].plot(t, col('st_done'), label='statuses written /s', color='#2ca02c', lw=0.8)
    ax0b = ax[0].twinx()
    ax0b.plot(t, col('done_mb'), label='MB/s completed', color='#9467bd', lw=0.8, ls='--')
    ax0b.set_ylabel('MB/s')
    ax[0].set_ylabel('per second')
    ax[0].legend(loc='upper left', fontsize=8)
    ax0b.legend(loc='upper right', fontsize=8)
    for k, c in (('unsub', '#8c564b'), ('held', '#e377c2'), ('waiting', '#1f77b4'), ('running', '#ff7f0e'),
                 ('st_pend', '#2ca02c'), ('unconsumed', '#7f7f7f'), ('requests', '#000000')):
        ax[1].plot(t, col(k), label='title requests' if k == 'requests' else k, color=c,
                   lw=1.6 if k == 'requests' else 1.0)
    ax[1].set_ylabel('count')
    ax[1].legend(loc='upper left', fontsize=8, ncol=4)
    for k, c in (('building', '#d62728'), ('instancelist', '#1f77b4'), ('object', '#2ca02c')):
        used, cap = col(k), col(k + '_cap')
        ax[2].plot(t, [100 * u / c_ if c_ and c_ == c_ else float('nan') for u, c_ in zip(used, cap)],
                   label=f'{k} %', color=c)
    ax[2].axhline(100, color='#999999', lw=0.8, ls=':')
    ax[2].set_ylabel('pool fill %')
    ax[2].legend(loc='upper left', fontsize=8)
    for k, c in (('read', '#1f77b4'), ('inflate', '#ff7f0e'), ('unpack', '#2ca02c'), ('write', '#d62728'),
                 ('guard', '#9467bd'), ('job', '#000000'), ('cpu', '#7f7f7f')):
        ax[3].plot(t, col(k), label=k, color=c, lw=1.4 if k in ('job', 'cpu') else 1.0)
    ax[3].set_ylabel('worker-s per s')
    ax[3].set_xlabel('seconds since the first line')
    ax[3].legend(loc='upper left', fontsize=8, ncol=7)
    prev = None
    for r in rows:
        s = r.get('srl_state')
        if s != prev and s is not None:
            for a in ax:
                a.axvline(r['t'], color='#bbbbbb', lw=0.8)
            ax[0].annotate(f'SRL {s}', (r['t'], 0), xycoords=('data', 'axes fraction'), fontsize=7,
                           rotation=90, va='bottom')
            prev = s
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png, dpi=110)


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    opt = lambda name: args[args.index(name) + 1] if name in args else None
    rows = parse(args[0])
    if not rows:
        sys.exit('no streamstat lines')
    if opt('--csv'):
        with open(opt('--csv'), 'w', newline='') as f:
            write_csv(rows, f)
    elif not opt('--png'):
        write_csv(rows, sys.stdout)
    if opt('--png'):
        plot(rows, opt('--png'), opt('--title') or args[0])


if __name__ == '__main__':
    main()

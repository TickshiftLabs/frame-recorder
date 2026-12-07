#!/usr/bin/env python3
"""Summarise a .cpuprofile from `recorder.py record --js-profile FILE`: where the page's main thread spent its time.

  tools/jsprofile.py FILE.cpuprofile [--top 25] [--frames N]

Self time is time in a function's own code; total time includes everything it called. Native browser calls (WebGL,
Canvas 2D) appear under their own names with no file. With --frames N, times are also shown per frame."""
import json, sys, collections

args = sys.argv[1:]
if not args or args[0] in ('-h', '--help'): sys.exit(__doc__)
top = int(args[args.index('--top') + 1]) if '--top' in args else 25
frames = int(args[args.index('--frames') + 1]) if '--frames' in args else 0
p = json.load(open(args[0]))
nodes = {n['id']: n for n in p['nodes']}
parent = {c: n['id'] for n in p['nodes'] for c in n.get('children', [])}
self_us = collections.Counter()
for nid, dt in zip(p['samples'], p['timeDeltas']): self_us[nid] += dt


def name(n):
    c = n['callFrame']; f = c['functionName'] or '(anonymous)'
    return f + (f"  {c['url'].split('/')[-1].split('?')[0]}:{c['lineNumber'] + 1}" if c['url'] else '')


by_self, by_total = collections.Counter(), collections.Counter()
for nid, us in self_us.items():
    by_self[name(nodes[nid])] += us
    seen, k = set(), nid
    while k is not None:                                  # each function on the stack once (recursion counted once)
        nm = name(nodes[k])
        if nm not in seen: seen.add(nm); by_total[nm] += us
        k = parent.get(k)
total = sum(self_us.values()); wall = (p['endTime'] - p['startTime'])
idle = by_self.get('(idle)', 0); busy = total - idle
per = (lambda us: f'{us / 1000 / frames:8.3f}') if frames else (lambda us: '')
print(f"profile: {wall / 1e6:.1f} s, main thread busy {busy / 1e6:.2f} s ({100 * busy / max(1, wall):.0f}%), idle {idle / 1e6:.2f} s" + (f', {busy / 1000 / frames:.2f} ms busy per frame over {frames} frames' if frames else ''))
for title, table in (('SELF time', by_self), ('TOTAL time (incl. callees)', by_total)):
    print(f"\n{title:<28}{'ms':>10}{'% busy':>8}" + (f"{'ms/frame':>9}" if frames else ''))
    for nm, us in [x for x in table.most_common(top + 4) if x[0] not in ('(idle)', '(root)')][:top]:
        print(f'  {nm[:70]:<70}{us / 1000:>10.1f}{100 * us / max(1, busy):>7.1f}%{per(us)}')

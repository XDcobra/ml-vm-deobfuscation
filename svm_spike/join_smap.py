"""Join a prototype step trace with the assembler's out.smap (byte offset -> sasm line) and classify
executed sites by pattern (feasibility study; heuristic provenance, not real labels)."""
import json, sys, re, collections
d = sys.argv[1]
smap = {}
for line in open(d + '/out.smap'):
    m = re.match(r'(\d+): (.*)', line.rstrip('\n'))
    if m and not m.group(2).startswith(':'):
        smap[int(m.group(1))] = m.group(2).strip()
steps = [json.loads(l) for l in open(d + '/steps.jsonl')]
def kind(txt):
    if re.match(r'mov :shuffle_\d+ r0', txt): return 'shuffle_jump'
    if re.match(r'mov :overlap_\d+ r0', txt): return 'overlap_jump'
    if txt.startswith('mov :') and txt.endswith(' r0'): return 'jmp_as_mov'
    return 'other'
c = collections.Counter(); sem = collections.Counter(); miss = 0; frames=set(); depth=collections.Counter()
for s in steps:
    t = smap.get(s['ip'])
    if t is None: miss += 1; continue
    assert t.split()[0] == s['sem'], (t, s['sem'])
    c[kind(t)] += 1; sem[s['sem']] += 1; frames.add(s['frame']); depth[s['depth']]+=1
n = len(steps)
print(f'steps={n} joined={n-miss} kinds={dict(c)} frames={len(frames)} depth={dict(depth)}')
print('top ops', sem.most_common(8))

from ml.engine import *
from collections import Counter
import sys
if not __debug__:raise RuntimeError('Khong bat tuy chon -O')
rr=rows(ROOT/'data/meta/manifest.csv')
assert all(len(set(r[k] for r in rr))==2240 for k in ['id','author_profile','sha256'])
assert all(hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()==r['sha256'] for r in rr)
assert len(set(read(ROOT/'data/meta/blocked.json')))==2480
for k in LAB:
 assert Counter(r['split'] for r in rr if r['label']==k)=={'train':200,'val':25,'test':30}
print('2240 anh Internet, 8 lop, 200 anh hoc moi lop. OK.')
for k in ['M8','M8_fix','M8_cam','control20']:
 d=ROOT/'results'/k;meta=read(d/'metrics.json')
 pp=[v for v in rows(d/'predictions.csv') if v.get('seed','42')=='42']
 for key in ['test','dark','blur','rotate','Test90','Test20']:
  g=[v for v in pp if v['set']==key];m=meta[key];assert len(g)==m['n']
  assert m['correct']==sum(v['label']==v['prediction'] for v in g)
  assert m['correct_accepted']==sum(v['label']==v['decision'] for v in g)
  assert m['rejected']==sum(v['decision']=='unknown' for v in g)
 cm=np.zeros((9,9),int)
 for a in pp:
  if a['set'] in ('unknown','unknown_test','test'):
   i=LAB.index(a['label']) if a['label'] in LAB else 8
   cm[i,(LAB+['unknown']).index(a['decision'])]+=1
 assert cm.tolist()==meta['open']['matrix']
 print(k,'OK',[(s,meta[s]['correct']) for s in ['test','Test90','Test20']])

summary=rows(ROOT/'results/internet8/summary.csv')
assert len(summary)==6
split=rows(ROOT/'results/internet8/split.csv')
test_paths=[r['path'] for r in split if r['role'] in ('known','other')]
assert len(test_paths)==len(set(test_paths))==250
for r in summary:
 d=ROOT/'results'/r['version']
 pp=rows(d/'predictions.csv')
 assert [x['path'] for x in pp]==test_paths
 known=sum(x['label']==x['decision'] for x in pp[:200])
 unknown=sum(x['decision']=='unknown' for x in pp[200:])
 assert (known,unknown,known+unknown)==tuple(int(r[k]) for k in ('accepted','unknown','total'))
 print(d.name,'OK',known+unknown,'/ 250')

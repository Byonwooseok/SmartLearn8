from ml.engine import *
import tensorflow as tf
out=ROOT/'results/internet8'
out.mkdir(exist_ok=True)
r=rows(ROOT/'data/meta/manifest.csv')
assert len(r)==2240 and all(len(set(x[k] for x in r))==2240 for k in ('author_profile','sha256','id'))
assert all(hashlib.sha256((ROOT/x['path']).read_bytes()).hexdigest()==x['sha256'] for x in r)
rng=np.random.default_rng(42)
def pick(s,l=None):
 return [int(i) for i in rng.permutation([i for i,x in enumerate(r) if x['split']==s and (l==None or x['label']==l)])]
first=[];extra=[];known=[];other=[]
for l in LAB:
 g=pick('train',l);first+=g[:175];extra+=g[175:];known+=pick('test',l)[:25]
for l,n in zip(['banana','camera','chair','hat'],[13,13,12,12]):other+=pick('unknown_test',l)[:n]
val=pick('val');cal=pick('unknown_cal')
parts=dict(first=first,extra=extra,val=val,cal=cal,known=known,other=other)
assert len(set(sum(parts.values(),[])))==2150
dump(out/'split.csv',[dict(role=k,**r[i]) for k,g in parts.items() for i in g])
print(tf.__version__,{k:len(g) for k,g in parts.items()},flush=True)
net=tf.keras.models.load_model(ROOT/'models/mobilenet.keras',compile=False)
Z=extract(net,r)
y=np.array([LAB.index(x['label']) if x['label'] in LAB else 8 for x in r])
summary=[]
for seed in (42,43,44):
 for ix in (first,first+extra):
  name=f'M8_net{len(ix)}_{seed}'
  d=ROOT/'results'/name
  def progress(e,z):
   line=dict(version=name,epoch=e,**{k:float(v) for k,v in z.items()})
   print(name,e,*(f'{v:.5f}' for v in z.values()),flush=True)
   write(out/'progress.json',line)
  h,hist=fit(Z[ix],y[ix],Z[val],y[val],seed,progress)
  C,th=select(h,Z[ix],y[ix],Z[val],Z[cal])
  save_model(d,h,hist,C,th,Z[ix],Z[val],y[val],dict(seed=seed,source='Open Images'))
  test=known+other
  p,q,s,g=predict(h,Z[test],C,th)
  t=y[test]
  pred=[dict(path=r[j]['path'],label=r[j]['label'],prediction=LAB[p[a]],score=float(s[a]),softmax=float(q[a].max()),decision=(LAB+['unknown'])[g[a]]) for a,j in enumerate(test)]
  dump(d/'predictions.csv',pred)
  m=metric(t[:200],p[:200]);m.update(correct_accepted=int(sum(g[:200]==t[:200])),rejected=int(sum(g[:200]==8)))
  u=int(sum(g[200:]==8))
  write(d/'metrics.json',dict(test=m,unknown=dict(n=50,rejected=u),open=metric(t,g,9)))
  z=dict(version=name,best_epoch=read(d/'done.json')['best'],epochs=len(hist),threshold=th,top1=m['correct'],accepted=m['correct_accepted'],rejected=m['rejected'],wrong=200-m['correct_accepted']-m['rejected'],unknown=u,total=m['correct_accepted']+u)
  print(z,flush=True);summary.append(z);dump(out/'summary.csv',summary)

from ml.engine import *
from ml.experiment import groups
def load(d):
 import tensorflow as tf
 return (tf.keras.models.load_model(d/'dense.keras',compile=False),np.load(d/'centers.npy'),read(d/'done.json')['threshold'])
def evaluate8(d,model):
 rr=rows(ROOT/'data/meta/manifest.csv');Z=np.load(ROOT/'models/features.npy');D=np.load(ROOT/'models/variants.npz')
 web=rows(ROOT/'data/meta/webcam.csv')
 report={};details=[]
 for name in ['test','dark','blur','rotate','Test90','Test20','unknown_test']:
  split=name if name not in ('dark','blur','rotate') else 'test'
  cam=name.startswith('Test')
  rr1=web if cam else rr
  X,t=groups(D['webcam'] if cam else Z,rr1,split)
  if name in D:X=D[name]
  p,q,s,g=predict(model[0],X,*model[1:])
  for r,i,v,k,j in zip([r for r in rr1 if r['split']==split],p,q,s,g):
   details.append(dict(set=name,path=r['path'],label=r['label'],prediction=LAB[i],softmax=float(max(v)),score=float(k),decision=(LAB+['unknown'])[j]))
  if name=='test':true=t;dec=g
  if name=='unknown_test':
   report['unknown']=dict(rejected=int((g==8).sum()),n=len(g))
   report['open']=metric(np.r_[true,t],np.r_[dec,g],9);continue
  r=metric(t,p)
  if cam:r['macro_f1']=None
  r.update(rejected=int((g==8).sum()),correct_accepted=int((g==t).sum()))
  report[name]=r
  print(d.name,name,r['correct'],r['rejected'],r['correct_accepted'],flush=True)
 write(d/'metrics.json',report);dump(d/'predictions.csv',details)
def train8(extra,targets,d,ids,progress=None):
 rr=rows(ROOT/'data/meta/manifest.csv');Z=np.load(ROOT/'models/features.npy')
 X,y=groups(Z,rr,'train');V,t=groups(Z,rr,'val');U,_=groups(Z,rr,'unknown_cal')
 if len(extra):X=np.vstack([X,extra]);y=np.r_[y,np.asarray(targets,int)]
 h,hist=fit(X,y,V,t,progress=progress)
 C,th=select(h,X,y,V,U)
 save_model(d,h,hist,C,th,X,V,t,ids)
 evaluate8(d,(h,C,th))
if __name__=='__main__':
 import tensorflow as tf
 net=tf.keras.models.load_model(ROOT/'models/mobilenet.keras',compile=False)
 rr=rows(ROOT/'data/meta/local.csv')
 F=extract(net,rr);np.save(ROOT/'models/local.npy',F)
 m=load(ROOT/'results/M8')
 p,q,s,g=predict(m[0],F,*m[1:]);t=np.array([LAB.index(r['label']) for r in rr])
 dump(ROOT/'data/meta/review.csv',[dict(path=r['path'],truth=r['label'],top=LAB[i],decision=(LAB+['unknown'])[j],corrected=int(i!=k)) for r,i,j,k in zip(rr,p,g,t)])
 for name,mask in [('M8_fix',p!=t),('M8_cam',np.ones(len(p),bool))]:
  print('extra',name,mask.sum(),flush=True)
  train8(F[mask],t[mask],ROOT/'results'/name,[r['path'] for i,r in enumerate(rr) if mask[i]])

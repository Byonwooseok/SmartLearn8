from ml.experiment import *
def study():
 rr=rows(ROOT/'data/meta/manifest.csv');Z=np.load(ROOT/'models/features.npy')
 X,y=groups(Z,rr,'train');V,t=groups(Z,rr,'val');T,a=groups(Z,rr,'test')
 web=rows(ROOT/'data/meta/webcam.csv')
 A,b=groups(np.load(ROOT/'models/variants.npz')['webcam'],web,'Test90')
 summary=[]
 for n in [50,100,200]:
  ix=np.concatenate([np.flatnonzero(y==k)[:n] for k in range(8)])
  for seed in [42,43,44]:
   head,h=fit(X[ix],y[ix],V,t,seed)
   row=dict(per_class=n,seed=seed,epoch=min(h,key=lambda v:v['val_loss'])['epoch'])
   for name,z,l in [('test',T,a),('webcam',A,b)]:
    p=head(z*10,training=False).numpy().argmax(1)
    row[name]=int((p==l).sum())
   print(row,flush=True);summary.append(row)
   dump(ROOT/'results/size.csv',summary)
if __name__=='__main__':study()

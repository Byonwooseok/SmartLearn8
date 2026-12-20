"""Thực nghiệm SmartLearn 8. Mọi ngưỡng được chọn trước khi chấm test."""
import os
os.environ.update(TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',CUDA_VISIBLE_DEVICES='-1')
import csv,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
ROOT=Path(__file__).resolve().parents[1]
NAMES=dict(mouse='Chuột máy tính',pen='Bút',smartphone='Điện thoại',bottle='Chai',keyboard='Bàn phím',book='Sách',cup='Tách cà phê',sunglasses='Kính râm')
LAB=list(NAMES)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,data):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def unit(x):return x/np.maximum(1e-30,np.linalg.norm(x,axis=1,keepdims=True))
def pixels(im,condition='normal'):
 im=im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
 if condition=='dark':im=ImageEnhance.Brightness(im).enhance(.45)
 if condition=='blur':im=im.filter(ImageFilter.GaussianBlur(2.0))
 if condition=='rotate':im=im.rotate(25,Image.Resampling.BILINEAR,fillcolor=(127,127,127))
 return np.asarray(im,np.float32)/127.5-1
def extract(net,rr,condition='normal'):
 import tensorflow as tf
 @tf.function(input_signature=[tf.TensorSpec((None,224,224,3),tf.float32)],autograph=False)
 def run(x):return net(x,training=False)
 z=[]
 for i in range(0,len(rr),32):
  a=[]
  for r in rr[i:i+32]:
   with Image.open((ROOT/'data' if r['path'].startswith('webcam/') else ROOT)/r['path']) as im:a.append(pixels(im,condition))
  z.append(run(np.stack(a)).numpy())
  if i%320==0: print(condition,i,len(rr),flush=True)
 return unit(np.concatenate(z))
def fit(X,y,V,t,seed=42,progress=None):
 import tensorflow as tf
 tf.keras.utils.set_random_seed(seed)
 k=tf.keras
 model=k.Sequential([k.Input((1280,)),k.layers.Dense(128,activation='relu'),k.layers.Dropout(.30),k.layers.Dense(8,activation='softmax')])
 model.compile(optimizer=k.optimizers.Adam(.001),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
 w=len(y)/(8*np.bincount(y,minlength=8))
 class Report(k.callbacks.Callback):
  def on_epoch_end(self,epoch,logs=None):
   if progress:progress(epoch+1,logs)
 h=model.fit(X*10,y,sample_weight=w[y].astype('float32'),validation_data=(V*10,t),batch_size=32,epochs=30,verbose=0,callbacks=[Report(),k.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)])
 hist=[dict(epoch=i+1,**{a:float(b[i]) for a,b in h.history.items()}) for i in range(len(h.epoch))]
 return model,hist
def metric(y,p,n=8):
 m=np.zeros((n,n),int);np.add.at(m,(y,p),1)
 f=2*m.diagonal()/np.maximum(m.sum(0)+m.sum(1),1)
 return dict(n=len(y),correct=int((y==p).sum()),accuracy=float((y==p).mean()),macro_f1=float(f.mean()),matrix=m.tolist())
def raw(head,X,C):
 q=head(X*10,training=False).numpy()
 p=q.argmax(1);similarity=np.sum(X*C[p],axis=1)
 return p,q,similarity
def select(head,X,y,V,U):
 C=unit(np.stack([X[y==i].mean(0) for i in range(8)]))
 _,q,sim=raw(head,np.vstack([V,U]),C)
 # Điểm kết hợp cố định. Chọn ngưỡng tối đa hóa balanced accuracy với tỷ lệ từ chối nhầm <=10%.
 score=sim*q.max(1)**.25
 best=(-1.,0.)
 for a in np.unique(np.r_[0.,score]):
  keep=(score[:len(V)]>=a).mean(); reject=(score[len(V):]<a).mean()
  if keep>=.90 and (keep+reject)/2>best[0]:best=(float((keep+reject)/2),float(a))
 return C,best[1]
def predict(head,X,C,threshold):
 p,q,sim=raw(head,X,C);score=sim*q.max(1)**.25
 return p,q,score,np.where(score<threshold,8,p)
def save_model(d,head,hist,C,th,X,V,t,extra):
 d.mkdir(exist_ok=True,parents=True)
 head.save(d/'dense.keras');dump(d/'history.csv',hist);np.save(d/'centers.npy',C)
 v=metric(t,raw(head,V,C)[0])
 write(d/'done.json',dict(**v,threshold=th,best=min(hist,key=lambda r:r['val_loss'])['epoch'],train=len(X),validation=len(t),extra=extra,labels=LAB))

"""SmartLearn Studio. Dữ liệu và mô hình chỉ xử lý trên máy đang chạy."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
import io,csv,json,base64,time,threading,hashlib,secrets,webbrowser,traceback
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from PIL import Image,ImageOps
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

from ml.engine import *
from ml.adapt import train8,load
DATA=ROOT/'studio8' if (ROOT/'studio8').exists() else ROOT/'data/studio8'
SAMPLES=DATA/'samples'
VERS=ROOT/'results'
SESSION=time.strftime('%Y%m%d_%H%M%S')
TOKEN=secrets.token_urlsafe(24)
lock=threading.RLock()
state=dict(active='M8_cam',labels=LAB,ready=False,busy=True,status='Đang mở MobileNetV2',progress=0)
def manifest():return read(DATA/'samples.json') if (DATA/'samples.json').exists() else {}
def versions():
 return sorted([d.parent.name for d in VERS.glob('*/metrics.json') if d.parent.name.startswith('M8') and (d.parent/'done.json').exists()],reverse=True)
def code(im):return hashlib.sha256(im.convert('RGB').resize((224,224)).tobytes()).hexdigest()
def activate(ver):
 global model
 if ver not in versions():raise ValueError("Chưa có phiên bản này")
 new=load(VERS/ver)
 with lock:
  model=new;state.update(active=ver,ready=True,status='Sẵn sàng',progress=0)
def boot():
 global net,embed,blocks
 import tensorflow as tf
 net=tf.keras.models.load_model(ROOT/'models/mobilenet.keras',compile=False)
 @tf.function(input_signature=[tf.TensorSpec([1,224,224,3],tf.float32)],autograph=False)
 def vector(a):return net(a,training=False)
 embed=vector
 vector(np.zeros((1,224,224,3),np.float32))
 blocks=set(read(ROOT/'data/meta/blocked.json'))
 activate('M8_cam')
def status():
 m=manifest()
 cnt={l:dict(train=200,local=0,new=0) for l in LAB}
 for r in rows(ROOT/'data/meta/local.csv'):cnt[r['label']]['local']+=1
 for v in m.values():cnt[v['label']]['new']+=1
 return dict(state,models=versions(),counts=cnt,samples=[dict(v,id=k) for k,v in reversed(list(m.items()))],problem='' if m else 'Hãy lưu ít nhất một mẫu đã xác nhận để học thêm.')
def decode(data):
 raw=base64.b64decode(data.split(',')[-1],validate=True)
 with Image.open(io.BytesIO(raw)) as im:
  if im.width*im.height>16000000:raise ValueError('Ảnh vượt 16 megapixel.')
  return ImageOps.exif_transpose(im).convert('RGB')
def classify(im):
 start=time.perf_counter()
 z=unit(embed(pixels(im)[None]).numpy())
 h,C,th=model
 p,q,v,g=predict(h,z,C,th)
 return dict(labels=LAB,scores=q[0].tolist(),ver=state['active'],ms=round((time.perf_counter()-start)*1000,1),score=float(v[0]),threshold=th,decision=(LAB+['unknown'])[g[0]],top=LAB[p[0]])
def save_sample(r):
 im=decode(r['img']);label=r['label'].strip().lower()
 name={**{v.lower():k for k,v in NAMES.items()},'chuột':'mouse','chai nước':'bottle',**{k:k for k in LAB},'vật lạ':'unknown','unknown':'unknown'}.get(label)
 if not name:raise ValueError('Chọn đúng tên trong danh sách 8 lớp hoặc Vật lạ khi kiểm thử.')
 key=code(im);m=manifest();test=r['split']=='test'
 if not test and (name=='unknown' or r['split']!='train'):raise ValueError('Chỉ ghi vật lạ trong chế độ kiểm thử.')
 if key in blocks or key in m or (DATA/'tests'/f'{key}.png').exists():raise ValueError('Ảnh đã có trong dữ liệu. Chọn ảnh mới.')
 pred=classify(im)
 row=dict(label=name,version=pred['ver'],prediction=pred['top'],decision=pred['decision'],score=pred['score'],correct=int(pred['decision']==name))
 if test:
  condition=r.get('condition','normal')
  if condition not in ('normal','dark','tilt','busy','far'):raise ValueError('Điều kiện không hợp lệ')
  obj=r.get('object','').strip()
  if obj and not all(c.isalnum() or c in ' -_' for c in obj):raise ValueError('Mã vật chỉ dùng chữ, số, gạch và khoảng trắng.')
  if obj.startswith('-'):raise ValueError('Mã vật cần bắt đầu bằng chữ hoặc số.')
  folder=DATA/'tests';folder.mkdir(exist_ok=True)
  im.save(folder/(key+'.png'))
  f=DATA/'webcam_test.csv';old=rows(f) if f.exists() else []
  dump(f,old+[dict(id=key,session=SESSION,object_id=obj[:48],condition=condition,**row)])
 else:
  im.save(SAMPLES/(key+'.png'));m[key]=dict(row,split='train')
  write(DATA/'samples.json',m)
 return row
def train(m):
 arr=np.load(ROOT/'models/local.npy');lr=rows(ROOT/'data/meta/local.csv')
 for k,v in m.items():v['path']=Path(os.path.relpath(SAMPLES/(k+'.png'),ROOT)).as_posix()
 allrows=lr+list(m.values())
 arr=np.vstack([arr,extract(net,list(m.values()))])
 ver=time.strftime('M8_%Y%m%d_%H%M%S')+'_'+secrets.token_hex(2)
 def progress(ep,logs):state.update(progress=min(ep*3,90),status=f"Epoch {ep}/30. Xác thực {logs['val_accuracy']:.1%}")
 train8(arr,[LAB.index(v['label']) for v in allrows],VERS/ver,[v['path'] for v in allrows],progress)
 write(VERS/ver/'review.json',m)
 state.update(status='Đã lưu '+ver+'. Chọn bản này rồi bấm Áp dụng.',progress=100)
def job(fn,*arg):
 try:fn(*arg)
 except Exception as e:traceback.print_exc();state.update(status='Lỗi. '+str(e),progress=0)
 finally:state['busy']=False
def action(r):
 with lock:
  cmd=r['cmd']
  if cmd=='state':return status()
  if cmd=='eval':
   if r['ver'] not in versions():raise ValueError('Không có phiên bản này')
   d=VERS/r['ver'];f=DATA/'webcam_test.csv'
   return dict(read(d/'done.json'),metrics=read(d/'metrics.json'),history=rows(d/'history.csv'),live=[v for v in rows(f) if v['version']==d.name] if f.exists() else [])
  if not state['ready'] or state['busy']:raise ValueError('Chờ mô hình sẵn sàng.')
  if cmd=='predict':return classify(decode(r['img']))
  if cmd=='save':return save_sample(r)
  if cmd=='remove':
   m=manifest();m.pop(r['id']);write(DATA/'samples.json',m);return {}
  if cmd=='train':
   fn=train;arg=manifest()
   if not arg:raise ValueError('Chưa có mẫu bổ sung.')
  elif cmd=='use':fn=activate;arg=r['ver']
  else:raise ValueError('Yêu cầu không hợp lệ')
  state.update(busy=True,status='Đang chuẩn bị',progress=1)
  threading.Thread(target=job,args=(fn,arg),daemon=False).start()
  return {}
class API(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,b,typ,code=200):
        self.send_response(code);self.send_header('Content-Type',typ);self.send_header('Cache-Control','no-store');self.send_header('X-Frame-Options','DENY');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.headers.get('Host')!=self.server.addr:return self.send_error(403)
        if self.path=='/':return self.send((ROOT/'frontend/studio8.html').read_bytes().replace(b'__TOKEN__',TOKEN.encode()),'text/html; charset=utf-8')
        if self.path.startswith('/photo/'+TOKEN+'/'):
            key=self.path.split('/')[-1]
            if key in manifest():return self.send((SAMPLES/(key+'.png')).read_bytes(),'image/png')
        self.send_error(404)
    def do_POST(self):
        if self.path!='/api' or self.headers.get('Host')!=self.server.addr or self.headers.get('X-Key')!=TOKEN or self.headers.get('Origin')!='http://'+self.server.addr:return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            if n<1 or n>7000000:raise ValueError('Kích thước yêu cầu không hợp lệ')
            result=action(json.loads(self.rfile.read(n)))
        except Exception as e:result={'error':str(e)}
        self.send(json.dumps(result).encode(),'application/json')
def serve():
    for d in [DATA,VERS,SAMPLES]:d.mkdir(exist_ok=True)
    srv=ThreadingHTTPServer(('127.0.0.1',0),API);srv.addr='127.0.0.1:'+str(srv.server_port)
    url='http://'+srv.addr+'/'
    print('Mo trong Chrome hoac Edge:',url,'\nNhan Ctrl+C de dung sau khi hoc xong.',flush=True)
    webbrowser.open(url)
    try:srv.serve_forever()
    except KeyboardInterrupt:pass
    finally:srv.server_close()

if __name__=='__main__':
 threading.Thread(target=job,args=(boot,),daemon=True).start()
 serve()

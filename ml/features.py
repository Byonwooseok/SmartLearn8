from ml.engine import *
def features(random=False):
 import tensorflow as tf
 rr=rows(ROOT/'data/meta/manifest.csv');web=rows(ROOT/'data/meta/webcam.csv')
 tf.keras.utils.set_random_seed(42)
 if random:
  net=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights=None,pooling='avg')
 else: net=tf.keras.models.load_model(ROOT/'models/mobilenet.keras',compile=False)
 z=extract(net,rr)
 if random:
  np.save(ROOT/'models/random.npy',z);return
 np.save(ROOT/'models/features.npy',z)
 test=[r for r in rr if r['split']=='test']
 zz={'webcam':extract(net,web)}
 for c in ('dark','blur','rotate'):zz[c]=extract(net,test,c)
 np.savez(ROOT/'models/variants.npz',**zz)
if __name__=='__main__':
 features();features(True)

from engine import *
def features(random=False):
 import tensorflow as tf
 rr=rows(ROOT/'manifest.csv');web=rows(ROOT/'webcam.csv')
 tf.keras.utils.set_random_seed(42)
 if random:
  net=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights=None,pooling='avg')
 else: net=tf.keras.models.load_model(ROOT/'mobilenet.keras',compile=False)
 z=extract(net,rr)
 if random:
  np.save(ROOT/'random.npy',z);return
 np.save(ROOT/'features.npy',z)
 test=[r for r in rr if r['split']=='test']
 zz={'webcam':extract(net,web)}
 for c in ('dark','blur','rotate'):zz[c]=extract(net,test,c)
 np.savez(ROOT/'variants.npz',**zz)
if __name__=='__main__':
 features();features(True)

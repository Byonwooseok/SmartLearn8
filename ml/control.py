"""Đối chứng việc học từ lỗi bằng 20 mẫu webcam ngẫu nhiên."""
from ml.adapt import *
def control():
 rr=rows(ROOT/'data/meta/local.csv')
 F=np.load(ROOT/'models/local.npy')
 ix=np.random.default_rng(42).choice(len(rr),size=20,replace=False)
 train8(F[ix],[LAB.index(rr[i]['label']) for i in ix],ROOT/'results'/'control20',[rr[i]['path'] for i in ix])
if __name__=='__main__':control()

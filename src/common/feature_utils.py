import librosa
import numpy as np
from docx import Document
from common.vad_utils import seg_sp,mid_seg
Lbl_dic={}
Prs=[(0,1),(3,4),(6,7),(9,10)]
def get_fft(Sig,sr,n_ft=1024,use_mid=True):
	if use_mid:
		Seg=mid_seg(Sig,sr)
	else:
		s0,s1,_,_,_,_=seg_sp(Sig,sr)
		Seg=Sig[s0:s1]
	fl=int(round(0.025*sr))
	hs=int(round(0.010*sr))
	Win=np.hamming(fl)
	if len(Seg)<fl: Seg=np.pad(Seg,(0,fl-len(Seg)))
	nf=max(1,(len(Seg)-fl)//hs+1)
	Acc=np.zeros(n_ft//2+1)
	for i in range(nf):
		st=i*hs
		Frm=Seg[st:st+fl]*Win
		Spc=np.abs(np.fft.rfft(Frm,n=n_ft))
		nrm=np.linalg.norm(Spc)
		if nrm>1e-12: Spc=Spc/nrm
		Acc+=Spc
	return Acc/nf
def get_mf(Sig,sr,n_mf=13,use_mid=False,cmn=True,n_ft=512,w_val=6.0):
	if use_mid:
		Seg=mid_seg(Sig,sr)
	else:
		s0,s1,_,_,_,_=seg_sp(Sig,sr,0.010,0.30,w_val)
		Seg=Sig[s0:s1]
	fl=int(round(0.025*sr))
	hs=int(round(0.010*sr))
	if len(Seg)<fl: Seg=np.pad(Seg,(0,fl-len(Seg)))
	M=librosa.feature.mfcc(y=Seg,sr=sr,n_mfcc=13,n_fft=n_ft,hop_length=hs,win_length=fl)
	if cmn: M=M-np.mean(M,axis=1,keepdims=True)
	if n_mf==13: return M.T
	nf=M.shape[1]
	wd=min(9,nf if nf%2==1 else nf-1)
	if wd<3:
		Pd=np.pad(M,((0,0),(0,3-nf)),mode='edge')
		wd=3
	else:
		Pd=M
	D1=librosa.feature.delta(Pd,width=wd,order=1)[:,:nf]
	if n_mf==26: return np.vstack([M,D1]).T
	D2=librosa.feature.delta(Pd,width=wd,order=2)[:,:nf]
	return np.vstack([M,D1,D2]).T
def load_lbl(doc_pth):
	global Lbl_dic
	Lbl_dic.clear()
	Doc=Document(doc_pth)
	Tbl=Doc.tables[0]
	for Row in Tbl.rows:
		Cels=[c.text.strip() for c in Row.cells]
		for ic,il in Prs:
			cd=Cels[ic]
			if cd.startswith('VC'): Lbl_dic[int(cd[2:])]=Cels[il]
	return dict(Lbl_dic)

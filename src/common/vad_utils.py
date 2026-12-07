import wave
import numpy as np
Pks=[]
def read_wav(pth):
	with wave.open(pth,'rb') as wf:
		sr=wf.getframerate()
		ch=wf.getnchannels()
		sw=wf.getsampwidth()
		buf=wf.readframes(wf.getnframes())
	dt=np.int16 if sw==2 else np.int32
	Sig=np.frombuffer(buf,dtype=dt).astype(np.float64)
	if ch>1: Sig=Sig.reshape(-1,ch).mean(axis=1)
	mx=np.max(np.abs(Sig))
	if mx>0: Sig=Sig/mx
	return Sig,sr
def get_ste(Sig,sr,win_sec=0.025,hop_sec=0.010):
	fl=int(round(sr*win_sec))
	hs=int(round(sr*hop_sec))
	nf=max(1,(len(Sig)-fl)//hs+1)
	Ste=np.zeros(nf)
	for i in range(nf):
		st=i*hs
		Frm=Sig[st:st+fl]
		Ste[i]=np.sum(Frm*Frm)
	mn=np.min(Ste)
	mx=np.max(Ste)
	if mx-mn>1e-12: return (Ste-mn)/(mx-mn),fl,hs
	return np.zeros_like(Ste),fl,hs
def hist_thr(Ste,nb=60,w_val=6.0):
	global Pks
	Pks.clear()
	H,Edg=np.histogram(Ste,bins=nb,range=(0.0,1.0))
	Ker=np.ones(3)/3.0
	Hs=np.convolve(H,Ker,mode='same')
	Cen=0.5*(Edg[:-1]+Edg[1:])
	for i in range(1,len(Hs)-1):
		if Hs[i]>=Hs[i-1] and Hs[i]>=Hs[i+1] and Hs[i]>0: Pks.append((Hs[i],Cen[i]))
	if len(Pks)>=2:
		Pks.sort(key=lambda x:x[1])
		m1=Pks[0][1]
		Pks_hi=sorted(Pks[1:],key=lambda x:x[0],reverse=True)
		m2=Pks_hi[0][1]
		if m2>m1: return (w_val*m1+m2)/(w_val+1.0)
	Ed=np.concatenate([Ste[:3],Ste[-3:]])
	return float(np.clip(np.mean(Ed)+3.0*np.std(Ed),0.01,0.15))
def seg_sp(Sig,sr,hop_sec=0.010,min_sil=0.30,w_val=6.0):
	Ste,fl,hs=get_ste(Sig,sr,0.025,hop_sec)
	thr=hist_thr(Ste,60,w_val)
	Msk=(Ste>=thr).astype(int)
	if np.sum(Msk)==0: return 0,len(Sig),0,len(Ste)-1,Ste,thr
	Idx=np.where(Msk==1)[0]
	f0,f1=int(Idx[0]),int(Idx[-1])
	mg=int(round(min_sil/hop_sec))
	i=f0
	while i<=f1:
		if Msk[i]==0:
			j=i
			while j<=f1 and Msk[j]==0: j+=1
			if j-i<mg: Msk[i:j]=1
			i=j
		else:
			i+=1
	Idx=np.where(Msk==1)[0]
	f0,f1=int(Idx[0]),int(Idx[-1])
	s0=max(0,f0*hs)
	s1=min(len(Sig),f1*hs+fl)
	return s0,s1,f0,f1,Ste,thr
def mid_seg(Sig,sr):
	s0,s1,_,_,_,_=seg_sp(Sig,sr)
	ln=s1-s0
	a=s0+ln//3
	b=s0+(2*ln)//3
	if b-a<int(0.03*sr): return Sig[s0:s1]
	return Sig[a:b]

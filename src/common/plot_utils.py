import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
def save_csv(Rows_lst,Hdr_lst,out_pth):
	with open(out_pth,'w',newline='',encoding='utf-8-sig') as f:
		Wr=csv.writer(f)
		Wr.writerow(Hdr_lst)
		Wr.writerows(Rows_lst)
def save_cm(Y_tr,Y_pr,Cls_lst,ttl,out_pth,hl_flg=True):
	Cm=confusion_matrix(Y_tr,Y_pr,labels=Cls_lst)
	Fig,Ax=plt.subplots(figsize=(7.5,6.2))
	Im=Ax.imshow(Cm,cmap='Blues')
	Fig.colorbar(Im,ax=Ax,fraction=0.046,pad=0.04)
	Ax.set_xticks(range(len(Cls_lst)))
	Ax.set_yticks(range(len(Cls_lst)))
	Ax.set_xticklabels([f'/{c}/' if len(c)==1 else c for c in Cls_lst],fontsize=10)
	Ax.set_yticklabels([f'/{c}/' if len(c)==1 else c for c in Cls_lst],fontsize=10)
	Ax.set_xlabel('Nhãn dự đoán',fontsize=11,fontweight='bold')
	Ax.set_ylabel('Nhãn đúng',fontsize=11,fontweight='bold')
	Ax.set_title(ttl,fontsize=12,fontweight='bold',pad=12)
	mx_val=Cm.max() if Cm.size else 1
	for i in range(len(Cls_lst)):
		for j in range(len(Cls_lst)):
			clr='white' if Cm[i,j]>0.55*mx_val else '#111827'
			Ax.text(j,i,str(Cm[i,j]),ha='center',va='center',color=clr,fontsize=11,fontweight='bold')
	if hl_flg and len(Cls_lst)>1:
		Diag=np.diag(Cm)
		Tot_row=Cm.sum(axis=1)
		Err_row=Tot_row-Diag
		i_ok=int(np.argmax(Diag))
		i_err=int(np.argmax(Err_row))
		Ax.add_patch(patches.Rectangle((i_ok-0.48,i_ok-0.48),0.96,0.96,fill=False,edgecolor='#16A34A',linewidth=3.0,label=f'Đúng nhiều nhất: /{Cls_lst[i_ok]}/ ({Diag[i_ok]}/{Tot_row[i_ok]})'))
		Ax.add_patch(patches.Rectangle((-0.48,i_err-0.48),len(Cls_lst)-0.04,0.96,fill=False,edgecolor='#DC2626',linewidth=2.5,linestyle='--',label=f'Sai nhiều nhất: /{Cls_lst[i_err]}/ ({Err_row[i_err]}/{Tot_row[i_err]})'))
		Ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.12),ncol=2,frameon=True,fontsize=9)
	plt.tight_layout()
	Fig.savefig(out_pth,dpi=200,bbox_inches='tight')
	plt.close(Fig)
	return Cm
def plot_2d(Fea_mat,Lbl_lst,Cls_lst,ttl,out_pth,use_pca=True,dim_idx=(0,1)):
	if use_pca and Fea_mat.shape[1]>2:
		Pca=PCA(n_components=2,random_state=42)
		Pts=Pca.fit_transform(Fea_mat)
		vr=Pca.explained_variance_ratio_
		xl=f'PC1 ({vr[0]*100:.1f}%)'
		yl=f'PC2 ({vr[1]*100:.1f}%)'
	else:
		Pts=Fea_mat[:,list(dim_idx)]
		xl=f'Chiều {dim_idx[0]+1}'
		yl=f'Chiều {dim_idx[1]+1}'
	Fig,Ax=plt.subplots(figsize=(8,6))
	Lbl_arr=np.array(Lbl_lst)
	Cmap=plt.get_cmap('tab10')
	for idx,c in enumerate(Cls_lst):
		Msk=Lbl_arr==c
		if np.any(Msk):
			lb=f'/{c}/' if len(c)==1 else c
			Ax.scatter(Pts[Msk,0],Pts[Msk,1],s=22,alpha=0.65,color=Cmap(idx%10),label=lb)
	Ax.set_xlabel(xl,fontsize=10)
	Ax.set_ylabel(yl,fontsize=10)
	Ax.set_title(ttl,fontsize=12,fontweight='bold')
	Ax.grid(True,alpha=0.25)
	Ax.legend(frameon=True,fontsize=9)
	plt.tight_layout()
	Fig.savefig(out_pth,dpi=200,bbox_inches='tight')
	plt.close(Fig)

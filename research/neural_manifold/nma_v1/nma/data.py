import numpy as np
from sklearn.datasets import load_digits,make_classification,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load(name,seed,npz=None):
    if name=='digits':
        X,y=load_digits(return_X_y=True);X=X.astype('f')/16
    elif name=='synthetic':
        X,y=make_classification(n_samples=4000,n_features=32,n_informative=16,n_redundant=8,n_classes=4,n_clusters_per_class=2,class_sep=1.2,flip_y=.01,random_state=12345);X=X.astype('f')
    elif name=='breast_cancer':
        X,y=load_breast_cancer(return_X_y=True);X=X.astype('f')
    elif name=='npz':
        if not npz:raise ValueError('--npz required')
        with np.load(npz,allow_pickle=False) as d:
            X=d['x_train'].reshape(len(d['x_train']),-1).astype('f');T=d['x_test'].reshape(len(d['x_test']),-1).astype('f');y=d['y_train'].reshape(-1);yt=d['y_test'].reshape(-1)
        if X.max()>1:X/=255;T/=255
        X,V,y,yv=train_test_split(X,y,test_size=.15,stratify=y,random_state=seed+1)
        return checked(X,V,T,y,yv,yt)
    else:raise ValueError(name)
    X,T,y,yt=train_test_split(X,y,test_size=.2,stratify=y,random_state=seed)
    X,V,y,yv=train_test_split(X,y,test_size=256 if name=='digits' else .18,stratify=y,random_state=seed+1)
    if name!='digits':
        scaler=StandardScaler().fit(X);X=scaler.transform(X).astype('f');V=scaler.transform(V).astype('f');T=scaler.transform(T).astype('f')
    return checked(X,V,T,y,yv,yt)
def checked(X,V,T,y,yv,yt):
    labels=np.unique(y)
    if not all(np.isin(a,labels).all() for a in (yv,yt)):raise ValueError('Unknown class')
    return X,V,T,np.searchsorted(labels,y),np.searchsorted(labels,yv),np.searchsorted(labels,yt)

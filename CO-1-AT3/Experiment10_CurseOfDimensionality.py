import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
for d in [2,10,50,100]:
 X=np.random.rand(1000,d)
 y=(X.sum(axis=1)>d/2).astype(int)
 Xtr,Xte,Ytr,Yte=train_test_split(X,y,test_size=.2,random_state=42)
 acc=KNeighborsClassifier().fit(Xtr,Ytr).score(Xte,Yte)
 dist=np.mean(np.linalg.norm(X[:100]-X[0],axis=1))
 print("Dimensions:",d," AvgDistance:",round(dist,3)," Accuracy:",round(acc,3))
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix
X,y=load_iris(return_X_y=True)
Xtr,Xte,Ytr,Yte=train_test_split(X,y,test_size=.2,random_state=42)
sc=StandardScaler();Xtr=sc.fit_transform(Xtr);Xte=sc.transform(Xte)
m=LogisticRegression();m.fit(Xtr,Ytr);p=m.predict(Xte)
print(accuracy_score(Yte,p));print(confusion_matrix(Yte,p))
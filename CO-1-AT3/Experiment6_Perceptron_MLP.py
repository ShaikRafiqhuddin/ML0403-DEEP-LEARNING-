from sklearn.datasets import make_classification
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
X,y=make_classification(n_samples=500,n_features=4,random_state=42)
Xtr,Xte,Ytr,Yte=train_test_split(X,y,test_size=.2,random_state=42)
p=Perceptron().fit(Xtr,Ytr)
m=MLPClassifier(hidden_layer_sizes=(10,),max_iter=1000).fit(Xtr,Ytr)
print("Perceptron",accuracy_score(Yte,p.predict(Xte)))
print("MLP",accuracy_score(Yte,m.predict(Xte)))
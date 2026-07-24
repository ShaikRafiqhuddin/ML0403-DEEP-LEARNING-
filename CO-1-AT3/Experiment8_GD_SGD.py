from sklearn.datasets import make_regression
from sklearn.linear_model import SGDRegressor,LinearRegression
X,y=make_regression(n_samples=200,n_features=1,noise=10,random_state=42)
print("Batch:",LinearRegression().fit(X,y).score(X,y))
print("SGD:",SGDRegressor(max_iter=1000).fit(X,y).score(X,y))
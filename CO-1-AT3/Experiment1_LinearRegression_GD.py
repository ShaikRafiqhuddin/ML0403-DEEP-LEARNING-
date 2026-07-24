import numpy as np
import matplotlib.pyplot as plt
X=np.array([1,2,3,4,5],float);Y=np.array([2,4,6,8,10],float)
m=b=0;lr=0.01;n=len(X);loss=[]
for _ in range(1000):
 p=m*X+b
 dm=(-2/n)*np.sum(X*(Y-p)); db=(-2/n)*np.sum(Y-p)
 m-=lr*dm; b-=lr*db
 loss.append(np.mean((Y-p)**2))
print(m,b)
plt.plot(loss);plt.show()
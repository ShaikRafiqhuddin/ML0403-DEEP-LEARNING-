import numpy as np
mu,sigma=5,2
d=np.random.normal(mu,sigma,1000)
print(np.mean(d),np.var(d))
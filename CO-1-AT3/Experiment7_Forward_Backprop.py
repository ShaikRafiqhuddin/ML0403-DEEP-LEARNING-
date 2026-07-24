import numpy as np
x=np.array([1,2]);w=np.array([0.5,-0.5]);b=0.1
z=np.dot(x,w)+b
y=1/(1+np.exp(-z))
print("Forward:",y)
target=1
error=target-y
grad=error*y*(1-y)
new_w=w+0.1*grad*x
print("Updated Weights:",new_w)
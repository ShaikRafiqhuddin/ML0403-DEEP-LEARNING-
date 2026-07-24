from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np
X=np.random.rand(1000,2)
y=(X[:,0]+X[:,1]>1).astype(int)
model=Sequential([Dense(8,input_dim=2,activation="relu"),Dense(1,activation="sigmoid")])
model.compile("adam","binary_crossentropy",metrics=["accuracy"])
model.fit(X,y,epochs=20,batch_size=32,verbose=1)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np
X=np.array([[0,0],[0,1],[1,0],[1,1]])
y=np.array([[0],[1],[1],[0]])
model=Sequential([Dense(4,input_dim=2,activation="relu"),Dense(1,activation="sigmoid")])
model.compile("adam","binary_crossentropy",metrics=["accuracy"])
model.fit(X,y,epochs=500,verbose=0)
print(model.predict(X))
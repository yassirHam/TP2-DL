import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
print(X_train.shape,y_train.shape)
print(X_test.shape,y_test.shape)
plt.imshow(X_train[0])
plt.show()

X_train = X_train.reshape(-1,3072)
X_test = X_test.reshape(-1,3072)
X_train=X_train/255.0
X_test=X_test/255.0

model = Sequential()
model.add(Dense(512,input_dim=3072,activation='relu'))
model.add(Dense(256,activation='relu'))
model.add(Dense(256,activation='softmax'))
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
training=model.fit(X_train,y_train,epochs=10,batch_size=64,validation_split=0.2,verbose=0)
loss,accuracy=model.evaluate(X_test,y_test,verbose=0)
print("ACCURACY:",accuracy)

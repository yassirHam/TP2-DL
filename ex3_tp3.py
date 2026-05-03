import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.boston_housing.load_data()
print(X_train.shape,y_train.shape)
print(X_test.shape,y_test.shape)
print(X_train[0])
print(y_train[0])
print(X_train.min(), X_train.max(), X_train.mean())

model = Sequential()
model.add(Dense(64,input_dim=13,activation='relu'))
model.add(Dense(32,activation='relu'))
model.add(Dense(1))

model.compile(optimizer='adam',loss='mean_squared_error',metrics=[tf.keras.metrics.RootMeanSquaredError()])
training=model.fit(X_train,y_train,epochs=50,batch_size=32,verbose=0)
loss,rmse=model.evaluate(X_test,y_test,verbose=0)
print("RMSE:",rmse)

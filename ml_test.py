import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

x = np.array([
    [1,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0],
    [0,1,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0],
    [0,0,1,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0],
    [1,1,1,0,0,0,0,1,0,0,1,1,1,0,0,1,0,0,0,0,1,1,1,0,0],
    [0,0,1,1,1,0,0,0,0,1,0,0,1,1,1,0,0,1,0,0,0,0,1,1,1],
    [1,1,1,0,0,0,0,1,0,0,1,1,1,0,0,0,0,1,0,0,1,1,1,0,0],
    [0,0,1,1,1,0,0,0,0,1,0,0,1,1,1,0,0,0,0,1,0,0,1,1,1],
    [0,0,0,1,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
    [0,1,1,1,0,0,0,0,1,0,0,1,1,1,0,0,1,0,0,0,0,1,1,1,0],
    [0,1,1,1,0,0,0,0,1,0,0,1,1,1,0,0,0,0,1,0,0,1,1,1,0]
], dtype='float32')

y = np.array([
    [1,0,0],
    [1,0,0],
    [1,0,0],
    [0,1,0],
    [0,1,0],
    [0,0,1],
    [0,0,1],
    [1,0,0],
    [0,1,0],
    [0,0,1]
], dtype='float32')

x_test = np.array([
    [0,0,0,1,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1],
    [0,0,0,1,1,0,0,0,0,0,0,0,1,1,1,0,0,1,0,0,0,0,1,1,1],
    [0,1,1,0,0,0,0,0,1,0,0,1,1,1,0,0,0,0,1,0,0,1,1,1,0]
], dtype='float32')

y_test = np.array([
    [1,0,0],
    [0,1,0],
    [0,0,1]
], dtype='float32')

n_props = x.shape[1]
n_out = y.shape[1]

model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(10, activation='relu', input_shape=(n_props,)))
model.add(tf.keras.layers.Dense(n_out, activation='softmax'))
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

logs = model.fit(x, y, epochs=400)

test_loss, test_acc = model.evaluate(x_test,  y_test)

print('\nTest accuracy:', test_acc)

x_pred = np.array([[0,1,1,1,0,1,0,0,1,0,0,1,1,1,0,0,0,0,1,0,0,1,1,1,0]], dtype='float32')
y_pred = model.predict(x_pred)

print('\nResult:', y_pred)

epochs = range(1, len(logs.history['accuracy'])+1)

plt.plot(epochs, logs.history['accuracy'])
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.show()

plt.plot(epochs, logs.history['loss'])
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()

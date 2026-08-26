import tensorflow as tf
from tensorflow.keras import layers, models

class MNISTModel:
    def __init__(self):
        self.model = self.build_model()

    def build_model(self):

        model = models.Sequential()
        model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Conv2D(64, (3, 3), activation='relu'))
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Flatten())
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.Dense(10, activation='softmax'))

        model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        return model

    def load_data(self):
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x_train = x_train.reshape((60000, 28, 28, 1)).astype('float32') / 255
        x_test = x_test.reshape((10000, 28, 28, 1)).astype('float32') / 255
        y_train = tf.keras.utils.to_categorical(y_train, 10)
        y_test = tf.keras.utils.to_categorical(y_test, 10)
        return (x_train, y_train), (x_test, y_test)

    def train(self, epochs=5, batch_size=64):
        (x_train, y_train), (x_test, y_test) = self.load_data()
        self.model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size)
        test_loss, test_acc = self.model.evaluate(x_test, y_test)
        print(f"Тестовая точность: {test_acc}")

    def save_model(self, path):
        self.model.save(path)

    def load_model(self, path):
        self.model = tf.keras.models.load_model(path)



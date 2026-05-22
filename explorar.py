import tensorflow as tf
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

classes = ['avião','carro','pássaro','gato','cervo',
           'cachorro','sapo','cavalo','navio','caminhão']

plt.figure(figsize=(10,4))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_train[i])
    plt.title(classes[y_train[i][0]], fontsize=9)
    plt.axis('off')
plt.tight_layout()
plt.show()

print("Imagens de treino:", x_train.shape)
print("Imagens de teste: ", x_test.shape)
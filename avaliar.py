import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

classes = ['avião','carro','pássaro','gato','cervo',
           'cachorro','sapo','cavalo','navio','caminhão']

(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_test = x_test / 255.0

model = tf.keras.models.load_model('meu_modelo.keras')
y_pred = np.argmax(model.predict(x_test), axis=1)
y_true = y_test.flatten()

print(classification_report(y_true, y_pred, target_names=classes))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes)
plt.title('Matriz de confusão')
plt.tight_layout()
plt.show()
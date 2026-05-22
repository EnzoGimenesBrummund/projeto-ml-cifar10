# Classificação de Imagens CIFAR-10 com CNN

Projeto de aprendizado em Machine Learning usando TensorFlow/Keras.

## Sobre o projeto
Rede neural convolucional (CNN) treinada para classificar imagens em 10 categorias:
avião, carro, pássaro, gato, cervo, cachorro, sapo, cavalo, navio e caminhão.

## Resultados
- Acurácia geral: 70%
- Melhor categoria: carro (F1: 0.81) e navio (F1: 0.80)
- Categoria mais difícil: gato (F1: 0.52) — frequentemente confundido com cachorro

## Arquivos
- `explorar.py` — visualiza amostras do dataset
- `treinar.py` — constrói e treina a CNN
- `avaliar.py` — gera métricas de precisão, recall, F1 e matriz de confusão

## Como rodar
pip install tensorflow numpy matplotlib scikit-learn seaborn

python explorar.py
python treinar.py
python avaliar.py

## Tecnologias
Python 3.8 | TensorFlow 2.12 | Keras | scikit-learn | matplotlib
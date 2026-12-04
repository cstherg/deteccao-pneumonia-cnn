
# -*- coding: utf-8 -*-

"""
Avaliação do modelo de classificação de radiografias.

Projeto original: TCC em Ciência e Tecnologia - UFERSA, 2023.
Revisão da metodologia de avaliação: 2026.

O modelo original é carregado sem realizar um novo treinamento.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

# 1. Definição dos caminhos

RAIZ = Path(__file__).resolve().parent.parent

CAMINHO_MODELO = RAIZ / "modelos" / "my_model.h5"
CAMINHO_TESTE = RAIZ / "dados" / "test"
PASTA_RESULTADOS = RAIZ / "resultados"

PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# 2. Carregamento do modelo original

print("\nCarregando modelo original...")

modelo = load_model(
    str(CAMINHO_MODELO),
    compile=False
)

# 3. Preparação das imagens de teste

gerador_teste = ImageDataGenerator(
    rescale=1.0 / 255
)

base_teste = gerador_teste.flow_from_directory(
    str(CAMINHO_TESTE),
    target_size=(64, 64),
    color_mode="rgb",
    classes=["NORMAL", "PNEUMONIA"],
    batch_size=32,
    class_mode="binary",
    shuffle=False
)

print("\nClasses:", base_teste.class_indices)
print("Total de imagens:", base_teste.samples)

# 4. Classificação das radiografias

base_teste.reset()

probabilidades = modelo.predict(
    base_teste,
    verbose=1
).flatten()

y_pred = (probabilidades > 0.5).astype(int)
y_true = base_teste.classes

assert len(y_pred) == len(y_true), (
    "Quantidade de previsões incompatível."
)

# 5. Cálculo das métricas

acuracia = accuracy_score(y_true, y_pred)

precisao = precision_score(
    y_true, y_pred, zero_division=0
)

sensibilidade = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

matriz = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

vn, fp, fn, vp = matriz.ravel()

especificidade = vn / (vn + fp)

auc = roc_auc_score(y_true, probabilidades)

# 6. Apresentação dos resultados

print("\n" + "=" * 50)
print("RESULTADOS DA AVALIAÇÃO")
print("=" * 50)

print(f"Acurácia:       {acuracia:.2%}")
print(f"Precisão:       {precisao:.2%}")
print(f"Sensibilidade:  {sensibilidade:.2%}")
print(f"Especificidade: {especificidade:.2%}")
print(f"F1-score:       {f1:.2%}")
print(f"AUC-ROC:        {auc:.4f}")

print("\nMatriz de confusão:")
print(matriz)

print("\nRelatório de classificação:")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Pneumonia"],
    digits=4,
    zero_division=0
))

# 7. Exportação das previsões

resultados = pd.DataFrame({
    "Imagem": base_teste.filenames,
    "Classe_real": y_true,
    "Probabilidade_pneumonia": probabilidades,
    "Classe_prevista": y_pred,
    "Acerto": y_true == y_pred
})

resultados.to_csv(
    PASTA_RESULTADOS / "previsoes_reavaliadas.csv",
    index=False
)

# 8. Exportação das métricas

metricas = pd.DataFrame({
    "Metrica": [
        "Acuracia",
        "Precisao",
        "Sensibilidade",
        "Especificidade",
        "F1-score",
        "AUC-ROC"
    ],
    "Valor": [
        acuracia,
        precisao,
        sensibilidade,
        especificidade,
        f1,
        auc
    ]
})

metricas.to_csv(
    PASTA_RESULTADOS / "metricas.csv",
    index=False
)

# 9. Gráfico da matriz de confusão

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Normal", "Pneumonia"]
).plot(
    cmap="Purples",
    ax=ax,
    colorbar=False
)

ax.set_title("Matriz de confusão")
ax.set_xlabel("Classe prevista")
ax.set_ylabel("Classe real")

plt.tight_layout()

plt.savefig(
    PASTA_RESULTADOS / "matriz_confusao.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 10. Gráfico da curva ROC

fpr, tpr, _ = roc_curve(
    y_true, probabilidades
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    color="#7952A3",
    linewidth=2,
    label=f"CNN (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("Taxa de falsos positivos")
plt.ylabel("Taxa de verdadeiros positivos")
plt.title("Curva ROC")
plt.legend(loc="lower right")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    PASTA_RESULTADOS / "curva_roc.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAvaliação concluída!")
print("Resultados salvos em:", PASTA_RESULTADOS)

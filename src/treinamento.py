
# -*- coding: utf-8 -*-

"""
Treinamento da Rede Neural Convolucional (CNN).

Projeto original: TCC em Ciencia e Tecnologia - UFERSA, 2023.
Organizacao e revisao do codigo: 2026.

A arquitetura original foi preservada.
Novos treinamentos nao substituem o modelo original.
"""

from pathlib import Path
from datetime import datetime
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Flatten,
    Dense,
    Dropout
)

from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator
)


# 1. Configuracoes gerais

RAIZ = Path(__file__).resolve().parent.parent

PASTA_TREINAMENTO = RAIZ / "dados" / "training"
PASTA_VALIDACAO = RAIZ / "dados" / "test"

TAMANHO_IMAGEM = (64, 64)
BATCH_TREINAMENTO = 67
BATCH_VALIDACAO = 32
EPOCAS = 55
SEMENTE = 42


# 2. Construcao da rede neural

def criar_modelo():

    modelo = Sequential([
        Input(shape=(64, 64, 3)),

        Conv2D(32, (3, 3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(32, (3, 3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        Dense(128, activation="relu"),
        Dropout(0.2),

        Dense(128, activation="relu"),
        Dropout(0.2),

        Dense(1, activation="sigmoid")
    ])

    modelo.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return modelo


# 3. Preparacao das imagens

def preparar_dados():

    gerador_treinamento = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=7,
        horizontal_flip=True,
        shear_range=0.2,
        height_shift_range=0.07,
        zoom_range=0.2
    )

    gerador_validacao = ImageDataGenerator(
        rescale=1.0 / 255
    )

    base_treinamento = (
        gerador_treinamento.flow_from_directory(
            str(PASTA_TREINAMENTO),
            target_size=TAMANHO_IMAGEM,
            color_mode="rgb",
            classes=["NORMAL", "PNEUMONIA"],
            batch_size=BATCH_TREINAMENTO,
            class_mode="binary",
            shuffle=True,
            seed=SEMENTE
        )
    )

    base_validacao = (
        gerador_validacao.flow_from_directory(
            str(PASTA_VALIDACAO),
            target_size=TAMANHO_IMAGEM,
            color_mode="rgb",
            classes=["NORMAL", "PNEUMONIA"],
            batch_size=BATCH_VALIDACAO,
            class_mode="binary",
            shuffle=False
        )
    )

    return base_treinamento, base_validacao


# 4. Graficos de treinamento

def gerar_graficos(historico, pasta):

    dados = pd.DataFrame(historico.history)
    dados.index = range(1, len(dados) + 1)
    dados.index.name = "Epoca"

    dados.to_csv(pasta / "historico.csv")

    # Grafico de acuracia

    plt.figure(figsize=(9, 5))

    plt.plot(
        dados.index,
        dados["accuracy"],
        label="Treinamento",
        color="#7952A3"
    )

    plt.plot(
        dados.index,
        dados["val_accuracy"],
        label="Validacao",
        color="#557FAE"
    )

    plt.xlabel("Epoca")
    plt.ylabel("Acuracia")
    plt.title("Acuracia durante o treinamento")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        pasta / "acuracia.png",
        dpi=300
    )

    plt.close()

    # Grafico da funcao de perda

    plt.figure(figsize=(9, 5))

    plt.plot(
        dados.index,
        dados["loss"],
        label="Treinamento",
        color="#7952A3"
    )

    plt.plot(
        dados.index,
        dados["val_loss"],
        label="Validacao",
        color="#557FAE"
    )

    plt.xlabel("Epoca")
    plt.ylabel("Loss")
    plt.title("Funcao de perda durante o treinamento")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        pasta / "loss.png",
        dpi=300
    )

    plt.close()


# 5. Execucao do treinamento

def treinar(epocas, verificar=False):

    tf.keras.utils.set_random_seed(SEMENTE)

    treinamento, validacao = preparar_dados()

    modelo = criar_modelo()

    print("\nClasses:", treinamento.class_indices)
    print("Imagens de treinamento:", treinamento.samples)
    print("Imagens de validacao:", validacao.samples)

    modelo.summary()

    if verificar:
        print("\nVerificacao concluida!")
        print("Nenhum treinamento foi realizado.")
        return

    identificador = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    pasta_saida = (
        RAIZ / "resultados" / "treinamentos"
        / identificador
    )

    pasta_saida.mkdir(
        parents=True,
        exist_ok=False
    )

    historico = modelo.fit(
        treinamento,
        epochs=epocas,
        validation_data=validacao
    )

    modelo.save(
        str(pasta_saida / "modelo_retreinado.keras")
    )

    gerar_graficos(
        historico,
        pasta_saida
    )

    print("\nTreinamento concluido!")
    print("Resultados salvos em:", pasta_saida)


# 6. Programa principal

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Treinamento da CNN."
    )

    parser.add_argument(
        "--epocas",
        type=int,
        default=EPOCAS
    )

    parser.add_argument(
        "--verificar",
        action="store_true",
        help="Verifica o modelo sem treinar."
    )

    args = parser.parse_args()

    if args.epocas < 1:
        parser.error("O numero de epocas deve ser positivo.")

    treinar(
        epocas=args.epocas,
        verificar=args.verificar
    )

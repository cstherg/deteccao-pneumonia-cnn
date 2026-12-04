
# -*- coding: utf-8 -*-

"""
Classificação individual de radiografias de tórax.

Projeto original: TCC em Ciência e Tecnologia - UFERSA, 2023.
Organização e atualização do código: 2026.
Finalidade exclusivamente acadêmica e experimental.
"""

from pathlib import Path
import argparse
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array


# Caminho do modelo original

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_MODELO = RAIZ / "modelos" / "my_model.h5"


def classificar_imagem(caminho_imagem):

    caminho_imagem = Path(caminho_imagem)

    if not caminho_imagem.is_file():
        raise FileNotFoundError(
            f"Imagem não encontrada: {caminho_imagem}"
        )

    # Carregamento do modelo
    modelo = load_model(
        str(CAMINHO_MODELO),
        compile=False
    )

    # Pré-processamento da imagem
    imagem = load_img(
        str(caminho_imagem),
        target_size=(64, 64),
        color_mode="rgb"
    )

    imagem = img_to_array(imagem)
    imagem = imagem / 255.0
    imagem = np.expand_dims(imagem, axis=0)

    # Classificação
    pontuacao = float(
        modelo.predict(imagem, verbose=0)[0][0]
    )

    if pontuacao > 0.5:
        classe = "Pneumonia"
    else:
        classe = "Normal"

    # Apresentação do resultado
    print("\n" + "=" * 50)
    print("CLASSIFICAÇÃO DA RADIOGRAFIA")
    print("=" * 50)

    print(f"Imagem: {caminho_imagem.name}")
    print(f"Classe prevista: {classe}")
    print(f"Saída sigmoid: {pontuacao:.4f}")
    print(f"Limiar de classificação: 0.5")

    print("=" * 50)
    print("Resultado experimental.")
    print("Não utilizar para diagnóstico clínico.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Classificação de radiografias usando CNN."
    )

    parser.add_argument(
        "imagem",
        help="Caminho da radiografia a ser classificada."
    )

    args = parser.parse_args()

    classificar_imagem(args.imagem)

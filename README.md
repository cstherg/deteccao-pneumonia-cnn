<h1 align="center">Detecção de Pneumonia com CNN</h1>

<p align="center">
  <b>Deep Learning · Visão Computacional · Imagens Médicas</b>
</p>

<p align="center">
  Trabalho de Conclusão de Curso — UFERSA, 2023<br>
  Revisão computacional — 2026
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:7952A3,100:C4A8E8&height=3" width="100%" alt="Divisor"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.16.2-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-3.8.0-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/NumPy-1.26.4-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"/>
</p>

## Sobre o projeto

Pesquisa desenvolvida no Bacharelado em Ciência e Tecnologia da Universidade Federal Rural do Semi-Árido (UFERSA), voltada à aplicação de redes neurais convolucionais na classificação de radiografias de tórax.

O modelo realiza uma classificação binária entre as categorias **Normal** e **Pneumonia**.

Em 2026, o projeto passou por uma revisão computacional, contemplando a recuperação do modelo salvo, a organização do código-fonte, a atualização das dependências e a revisão da metodologia de avaliação.

## Desempenho do modelo

<table align="center">
<tr>
<td align="center" width="300">
<h2>83,65%</h2>
<b>Acurácia</b>
</td>
<td align="center" width="300">
<h2>91,79%</h2>
<b>Sensibilidade</b>
</td>
</tr>
<tr>
<td align="center">
<h2>87,53%</h2>
<b>F1-score</b>
</td>
<td align="center">
<h2>0,9013</h2>
<b>AUC-ROC</b>
</td>
</tr>
</table>

<p align="center">
  <sub>Resultados da reavaliação de 624 radiografias, sem novo treinamento.</sub>
</p>

## Base de dados

A pesquisa utiliza o conjunto de dados [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), disponibilizado na plataforma Kaggle.

<table align="center">
<tr>
<td align="center" width="300">
<h2>5.232</h2>
Imagens de treinamento
</td>
<td align="center" width="300">
<h2>624</h2>
Imagens de avaliação
</td>
</tr>
</table>

| Conjunto | Normal | Pneumonia | Total |
| --- | ---: | ---: | ---: |
| Treinamento | 1.349 | 3.883 | 5.232 |
| Avaliação | 234 | 390 | 624 |
| **Total** | **1.583** | **4.273** | **5.856** |

Quantidades verificadas durante a revisão de 2026. O documento original registra uma imagem adicional no conjunto de treinamento.

A base de imagens não é distribuída neste repositório.

### Referência da base de dados

KERMANY, Daniel; ZHANG, Kang; GOLDBAUM, Michael.
Labeled Optical Coherence Tomography (OCT) and Chest
X-Ray Images for Classification. Mendeley Data, V2, 2018.

- [Fonte original da base de dados](https://doi.org/10.17632/rscbjbr9sj.2)
- [Licença CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Metodologia

O processamento das radiografias envolve:

- Redimensionamento para 64 × 64 pixels.
- Normalização dos valores dos pixels.
- Aumento de dados no conjunto de treinamento.
- Extração de características pela CNN.
- Classificação binária e avaliação do desempenho.

## Arquitetura da rede neural

```mermaid
flowchart TD
    A["Entrada: 64 x 64 x 3"];
    B["Conv2D + BatchNorm + MaxPooling"];
    C["Conv2D + BatchNorm + MaxPooling"];
    D["Flatten: 6272"];
    E["Dense: 128 + Dropout"];
    F["Dense: 128 + Dropout"];
    G["Dense: 1 + Sigmoid"];
    A --> B --> C --> D --> E --> F --> G;
    classDef destaque fill:#7952A3,stroke:#65458C,color:#ffffff;
    classDef camada fill:#EDE5F7,stroke:#9674C2,color:#302340;
    class A,G destaque;
    class B,C,D,E,F camada;
```

<p align="center">
  <b>829.985 parâmetros totais</b><br>
  829.857 treináveis · 128 não treináveis
</p>

| Configuração | Valor |
| --- | --- |
| Camadas convolucionais | 2 |
| Filtros por camada | 32 |
| Kernel | 3 × 3 |
| MaxPooling | 2 × 2 |
| Camadas densas | 128, 128 e 1 |
| Dropout | 20% |
| Ativação | ReLU e Sigmoid |
| Otimizador | Adam |
| Função de perda | Binary Crossentropy |
| Épocas no TCC original | 55 |
| Limiar de classificação | 0,5 |

### Modelo recuperado

| Característica | Informação |
| --- | --- |
| Formato | HDF5 (.h5) |
| Tamanho | 10,02 MB |
| Keras no salvamento | 3.10.0 |
| Backend | TensorFlow |
| Keras na reavaliação | 3.8.0 |
| TensorFlow na reavaliação | 2.16.2 |

O modelo foi recuperado e executado com sucesso durante
a revisão computacional de 2026, sem alteração dos pesos
armazenados ou necessidade de um novo treinamento.

## Resultados experimentais

### Matriz de confusão e curva ROC

| Matriz de confusão | Curva ROC |
| :---: | :---: |
| ![Matriz de confusão](./resultados/matriz_confusao.png) | ![Curva ROC](./resultados/curva_roc.png) |

O modelo classificou corretamente **522 das 624 radiografias** avaliadas.

| Métrica | Resultado |
| --- | ---: |
| Acurácia | 83,65% |
| Precisão — Pneumonia | 83,64% |
| Sensibilidade | 91,79% |
| Especificidade | 70,09% |
| F1-score — Pneumonia | 87,53% |
| AUC-ROC | 0,9013 |

Os valores completos estão disponíveis no arquivo [metricas.csv](./resultados/metricas.csv).

### Classificação individual

| Classe real | Classe prevista | Saída sigmoid |
| --- | --- | ---: |
| Normal | Normal | 0,0942 |
| Pneumonia | Pneumonia | 0,9485 |

A saída sigmoid representa uma pontuação do modelo, não uma probabilidade clínica validada.

### Revisão dos resultados históricos

O TCC de 2023 reportou uma acurácia de 96,96%. Na revisão de 2026, o modelo recuperado apresentou acurácia de 83,65% nas 624 imagens avaliadas.

A revisão corrigiu um possível desalinhamento entre as previsões e as classes reais presente no código histórico.

Não foi possível confirmar a origem exata da métrica de 2023. O arquivo recuperado apresenta data de modificação de junho de 2025, não sendo possível assegurar que seus pesos sejam idênticos aos do treinamento original.

As imagens avaliadas foram utilizadas na validação da pesquisa original. Portanto, esta reavaliação não constitui um teste independente.

## Estrutura do repositório

```text
deteccao-pneumonia-cnn/
├── resultados/
│   ├── curva_roc.png
│   ├── matriz_confusao.png
│   └── metricas.csv
├── src/
│   ├── avaliacao.py
│   ├── classificacao.py
│   └── treinamento.py
├── .gitignore
├── requirements.txt
└── README.md
```

| Arquivo | Funcionalidade |
| --- | --- |
| [avaliacao.py](./src/avaliacao.py) | Avaliação do modelo e geração das métricas |
| [classificacao.py](./src/classificacao.py) | Classificação individual de imagens |
| [treinamento.py](./src/treinamento.py) | Construção e treinamento da CNN |

## Histórico do projeto

| Período | Desenvolvimento |
| --- | --- |
| 2023 | Desenvolvimento da pesquisa e conclusão do TCC |
| 2026 | Recuperação do modelo, reorganização dos códigos e reavaliação |

Os códigos históricos estão preservados no diretório
`original_2023/`, mantendo suas características originais.

As versões revisadas estão disponíveis no diretório `src/`
e são recomendadas para a execução do projeto no ambiente atualizado.

## Instalação e execução

Ambiente testado: Windows, Python 3.10 e TensorFlow 2.16.2, utilizando CPU.

### Configuração do ambiente

```bash
conda create -n tcc-cnn python=3.10 -y
conda activate tcc-cnn
python -m pip install -r requirements.txt
```

### Organização dos dados

Baixe as radiografias na fonte original e organize os arquivos localmente:

```text
dados/
├── training/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Os scripts de avaliação e classificação requerem o modelo salvo em `modelos/my_model.h5`.

O modelo recuperado permanece armazenado localmente enquanto suas permissões de distribuição são verificadas.

### Avaliação do modelo salvo

```bash
python src/avaliacao.py
```

### Classificação individual

```bash
python src/classificacao.py "caminho/imagem.jpeg"
```

### Verificação da arquitetura

```bash
python src/treinamento.py --verificar
```

### Novo treinamento

```bash
python src/treinamento.py --epocas 55
```

A arquitetura e um lote de treinamento foram testados em 2026. Um novo treinamento completo ainda não foi realizado.

## Limitações e trabalhos futuros

- Avaliação com bases de dados independentes.
- Investigação de estratégias para melhorar a especificidade.
- Comparação com outras arquiteturas de aprendizado profundo.
- Aplicação de técnicas de interpretabilidade, como Grad-CAM.

## Documentação acadêmica

**Título original:** A utilização de redes neurais convolucionais para a identificação de doenças respiratórias em radiografias de tórax.

**Autora:** Stheffany da Câmara Guilhermino.

**Instituição:** Universidade Federal Rural do Semi-Árido — UFERSA.

**Curso:** Bacharelado em Ciência e Tecnologia.

**Ano:** 2023.

### Autoria e desenvolvimento

A pesquisa, a implementação da rede neural convolucional e o
treinamento do modelo foram desenvolvidos por Stheffany da Câmara
Guilhermino, sob orientação acadêmica, durante o Bacharelado em
Ciência e Tecnologia da UFERSA.

Em 2026, o projeto foi revisitado para atualização do ambiente
computacional, reorganização dos códigos, recuperação do modelo
salvo e análise complementar do desempenho.

[Consultar o TCC completo no Repositório Institucional da UFERSA](https://repositorio.ufersa.edu.br/server/api/core/bitstreams/1426fba3-c79d-46da-9e50-ca361e1d8a00/content)

---

<p align="center">
  <sub>Projeto de finalidade acadêmica, científica e experimental.<br>
  Não validado para diagnóstico clínico.</sub>
</p>

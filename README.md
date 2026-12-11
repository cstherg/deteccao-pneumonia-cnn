<h1 align="center">Detecção de Pneumonia com CNN</h1>

<p align="center">
  <b>Deep Learning · Visão Computacional · Imagens Médicas</b>
</p>

<p align="center">
  Trabalho de Conclusão de Curso — UFERSA, 2023<br>
  Stheffany da Câmara Guilhermino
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

Pesquisa desenvolvida como Trabalho de Conclusão de Curso do Bacharelado em Ciência e Tecnologia da Universidade Federal Rural do Semi-Árido (UFERSA), em 2023, com foco na aplicação de redes neurais convolucionais (CNNs) à classificação de radiografias de tórax.

A proposta consiste na classificação binária de imagens nas categorias **Normal** e **Pneumonia**, por meio de uma arquitetura convolucional implementada e treinada pela autora, sob orientação acadêmica.

Em 2026, o projeto foi revisitado para atualização do ambiente computacional, organização do código e ampliação da análise experimental.

## Desempenho experimental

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
  <sub>Reavaliação de 2026: 624 radiografias, utilizando os pesos do modelo disponível.</sub>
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

<table align="center">
<thead>
<tr>
<th align="center">Conjunto</th>
<th align="center">Normal</th>
<th align="center">Pneumonia</th>
<th align="center">Total</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left">Treinamento</td>
<td align="right">1.349</td>
<td align="right">3.883</td>
<td align="right">5.232</td>
</tr>
<tr>
<td align="left">Avaliação</td>
<td align="right">234</td>
<td align="right">390</td>
<td align="right">624</td>
</tr>
<tr>
<td align="left"><strong>Total</strong></td>
<td align="right"><strong>1.583</strong></td>
<td align="right"><strong>4.273</strong></td>
<td align="right"><strong>5.856</strong></td>
</tr>
</tbody>
</table>

A tabela apresenta as quantidades verificadas na base disponível em 2026. O TCC registra 5.233 imagens de treinamento.

As imagens não integram este repositório e podem ser obtidas na fonte indicada.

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

<p align="center">
  <img src="./assets/arquitetura_cnn.svg" width="100%" alt="Arquitetura da rede neural convolucional"/>
</p>

<p align="center">
  <b>829.985 parâmetros totais</b><br>
  829.857 treináveis · 128 não treináveis
</p>

<table align="center">
<thead>
<tr>
<th align="center">Configuração</th>
<th align="center">Valor</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left">Camadas convolucionais</td>
<td align="left">2</td>
</tr>
<tr>
<td align="left">Filtros por camada</td>
<td align="left">32</td>
</tr>
<tr>
<td align="left">Kernel</td>
<td align="left">3 × 3</td>
</tr>
<tr>
<td align="left">MaxPooling</td>
<td align="left">2 × 2</td>
</tr>
<tr>
<td align="left">Camadas densas</td>
<td align="left">128, 128 e 1</td>
</tr>
<tr>
<td align="left">Dropout</td>
<td align="left">20%</td>
</tr>
<tr>
<td align="left">Ativação</td>
<td align="left">ReLU e Sigmoid</td>
</tr>
<tr>
<td align="left">Otimizador</td>
<td align="left">Adam</td>
</tr>
<tr>
<td align="left">Função de perda</td>
<td align="left">Binary Crossentropy</td>
</tr>
<tr>
<td align="left">Épocas no TCC original</td>
<td align="left">55</td>
</tr>
<tr>
<td align="left">Limiar de classificação</td>
<td align="left">0,5</td>
</tr>
</tbody>
</table>

### Ambiente e formato do modelo

<table align="center">
<thead>
<tr>
<th align="center">Característica</th>
<th align="center">Informação</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left">Formato</td>
<td align="left">HDF5 (.h5)</td>
</tr>
<tr>
<td align="left">Linguagem</td>
<td align="left">Python 3.10</td>
</tr>
<tr>
<td align="left">Framework</td>
<td align="left">TensorFlow 2.16.2</td>
</tr>
<tr>
<td align="left">API</td>
<td align="left">Keras 3.8.0</td>
</tr>
</tbody>
</table>

A avaliação experimental de 2026 foi realizada utilizando os pesos previamente treinados, sem um novo ciclo de treinamento.


## Resultados experimentais

### Matriz de confusão e curva ROC

<table align="center">
<thead>
<tr>
<th align="center">Matriz de confusão</th>
<th align="center">Curva ROC</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><a href="./resultados/matriz_confusao.png"><img src="./resultados/matriz_confusao.png" alt="Matriz de confusão"/></a></td>
<td align="center"><a href="./resultados/curva_roc.png"><img src="./resultados/curva_roc.png" alt="Curva ROC"/></a></td>
</tr>
</tbody>
</table>

O modelo classificou corretamente **522 das 624 radiografias** avaliadas.

<table align="center">
<thead>
<tr>
<th align="center">Métrica</th>
<th align="center">Resultado</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left">Acurácia</td>
<td align="right">83,65%</td>
</tr>
<tr>
<td align="left">Precisão — Pneumonia</td>
<td align="right">83,64%</td>
</tr>
<tr>
<td align="left">Sensibilidade</td>
<td align="right">91,79%</td>
</tr>
<tr>
<td align="left">Especificidade</td>
<td align="right">70,09%</td>
</tr>
<tr>
<td align="left">F1-score — Pneumonia</td>
<td align="right">87,53%</td>
</tr>
<tr>
<td align="left">AUC-ROC</td>
<td align="right">0,9013</td>
</tr>
</tbody>
</table>

Os valores completos estão disponíveis no arquivo [metricas.csv](./resultados/metricas.csv).

### Classificação individual

<table align="center">
<thead>
<tr>
<th align="center">Classe real</th>
<th align="center">Classe prevista</th>
<th align="center">Saída sigmoid</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left">Normal</td>
<td align="left">Normal</td>
<td align="right">0,0942</td>
</tr>
<tr>
<td align="left">Pneumonia</td>
<td align="left">Pneumonia</td>
<td align="right">0,9485</td>
</tr>
</tbody>
</table>

A saída sigmoid representa uma pontuação do modelo, não uma probabilidade clínica validada.

### Contexto dos resultados

O TCC de 2023 registrou acurácia de **96,96%**. Na reavaliação de 2026, o modelo disponível apresentou acurácia de **83,65%**, com análise complementar de precisão, sensibilidade, especificidade, F1-score e AUC-ROC.

O procedimento atualizado mantém a ordem das imagens durante a avaliação (`shuffle=False`), para preservar a correspondência entre as previsões e as classes de referência.

Os resultados são apresentados separadamente: o cálculo exato da métrica histórica não pôde ser reconstituído, e a equivalência dos pesos do arquivo disponível (modificado em junho de 2025) com os do treinamento de 2023 não foi confirmada. Por isso, as duas métricas não devem ser interpretadas como uma comparação direta de desempenho.

A reavaliação utiliza imagens empregadas na validação da pesquisa original e não constitui um teste independente.

## Estrutura do repositório

```text
deteccao-pneumonia-cnn/
├── assets/
│   └── arquitetura_cnn.svg
├── original_2023/
│   └── cnn_original.py
├── resultados/
│   ├── curva_roc.png
│   ├── matriz_confusao.png
│   └── metricas.csv
├── src/
│   ├── avaliacao.py
│   ├── classificacao.py
│   └── treinamento.py
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

<table align="center">
<thead>
<tr>
<th align="center">Arquivo</th>
<th align="center">Funcionalidade</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left"><a href="./src/avaliacao.py">avaliacao.py</a></td>
<td align="left">Avaliação do modelo e geração das métricas</td>
</tr>
<tr>
<td align="left"><a href="./src/classificacao.py">classificacao.py</a></td>
<td align="left">Classificação individual de imagens</td>
</tr>
<tr>
<td align="left"><a href="./src/treinamento.py">treinamento.py</a></td>
<td align="left">Construção e treinamento da CNN</td>
</tr>
</tbody>
</table>

## Histórico do projeto

<table align="center">
<thead>
<tr>
<th align="center">Período</th>
<th align="center">Desenvolvimento</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left">2023</td>
<td align="left">Desenvolvimento da pesquisa, implementação e treinamento da CNN e conclusão do TCC.</td>
</tr>
<tr>
<td align="left">2026</td>
<td align="left">Atualização do ambiente computacional, organização do repositório e ampliação da avaliação experimental.</td>
</tr>
</tbody>
</table>

O diretório `original_2023/` preserva o código histórico da pesquisa em [cnn_original.py](./original_2023/cnn_original.py), anteriormente denominado `rede neurais.py`. A implementação revisada em `src/` é recomendada para execução no ambiente atualizado.

## Instalação e execução

Ambiente de execução testado: Windows, Python 3.10, TensorFlow 2.16.2 e Keras 3.8.0, utilizando CPU. Execute os comandos a partir da pasta raiz do repositório, em um terminal com Conda disponível.

### Obtenção do código

```bash
git clone https://github.com/cstherg/deteccao-pneumonia-cnn.git
cd deteccao-pneumonia-cnn
```

### Configuração do ambiente

```bash
conda create -n tcc-cnn python=3.10 -y
conda activate tcc-cnn
python -m pip install -r requirements.txt
```

### Organização dos dados

Baixe a base [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) e organize as imagens localmente conforme a estrutura abaixo. Se a pasta de treinamento se chamar `train/` na distribuição baixada, utilize o nome `training/` nesta estrutura:

```text
dados/
├── training/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

### Verificação da arquitetura

```bash
python src/treinamento.py --verificar
```

### Treinamento da rede neural

```bash
python src/treinamento.py --epocas 55
```

Na revisão de 2026, foram testadas a construção da arquitetura e a execução de um lote de treinamento, sem executar um novo ciclo completo.

### Disponibilidade do modelo

Os pesos utilizados na reavaliação não são distribuídos neste repositório. Para executar os scripts de avaliação e classificação, utilize um modelo compatível salvo em `modelos/my_model.h5`, que pode ser obtido por meio de um novo treinamento com o código disponibilizado. Os resultados de um novo treinamento podem diferir dos apresentados neste documento.

### Avaliação do modelo salvo

```bash
python src/avaliacao.py
```

### Classificação individual

```bash
python src/classificacao.py "caminho/imagem.jpeg"
```

## Perspectivas de pesquisa e limitações

- Avaliação da capacidade de generalização em bases de dados independentes.
- Investigação de estratégias para melhorar a especificidade.
- Comparação com outras arquiteturas de aprendizado profundo.
- Exploração de técnicas de interpretabilidade, como Grad-CAM.

## Documentação acadêmica

**Título original:** A utilização de redes neurais convolucionais para a identificação de doenças respiratórias em radiografias de tórax.

**Autora do TCC:** Stheffany da Câmara Guilhermino.

**Instituição:** Universidade Federal Rural do Semi-Árido — UFERSA.

**Curso:** Bacharelado em Ciência e Tecnologia.

**Ano:** 2023.

### Autoria e desenvolvimento

A implementação da CNN, o treinamento do modelo e a análise experimental da pesquisa original foram realizados por Stheffany da Câmara Guilhermino, sob orientação acadêmica. O artigo que integra o TCC também credita Paulo César Linhares da Silva e Suene Campos Duarte como autores.

[Consultar o TCC completo no Repositório Institucional da UFERSA](https://repositorio.ufersa.edu.br/server/api/core/bitstreams/1426fba3-c79d-46da-9e50-ca361e1d8a00/content)

## Direitos autorais

**Copyright © 2023–2026 Stheffany da Câmara Guilhermino. Todos os direitos reservados.**

O código e os materiais originais são disponibilizados para apresentação acadêmica, científica e profissional, sem licença geral de reutilização. Consulte o [aviso de direitos autorais](./LICENSE). Materiais de terceiros permanecem sujeitos às suas respectivas licenças.

---

<p align="center">
  <sub>Projeto de finalidade acadêmica, científica e experimental.<br>
  Não validado para diagnóstico clínico.</sub>
</p>

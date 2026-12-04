

<div align="center">



\# Detecção de Pneumonia utilizando Redes Neurais Convolucionais



\*\*Deep Learning · Visão Computacional · Imagens Médicas\*\*



Trabalho de Conclusão de Curso — UFERSA, 2023  

Revisão computacional e organização do projeto — 2026



<img src="https://capsule-render.vercel.app/api?type=rect\&color=0:65458C,100:C4A8E8\&height=3" width="100%"/>



<br>



<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square\&logo=python\&logoColor=white"/>

<img src="https://img.shields.io/badge/TensorFlow-2.16.2-FF6F00?style=flat-square\&logo=tensorflow\&logoColor=white"/>

<img src="https://img.shields.io/badge/Keras-3.8.0-D00000?style=flat-square\&logo=keras\&logoColor=white"/>

<img src="https://img.shields.io/badge/NumPy-1.26.4-013243?style=flat-square\&logo=numpy\&logoColor=white"/>



</div>



\## Sobre o projeto



Pesquisa desenvolvida como Trabalho de Conclusão de Curso do Bacharelado em Ciência e Tecnologia da Universidade Federal Rural do Semi-Árido (UFERSA), em 2023.



O projeto investiga a aplicação de Redes Neurais Convolucionais (CNNs) na identificação de padrões associados à pneumonia em radiografias de tórax, realizando uma classificação binária entre as categorias \*\*Normal\*\* e \*\*Pneumonia\*\*.



Em 2026, o projeto passou por uma revisão computacional, com recuperação do modelo salvo, reorganização dos códigos, atualização das dependências e reavaliação do desempenho.



\## Base de dados



Foi utilizado o conjunto de dados \[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), disponibilizado por Paul Mooney na plataforma Kaggle.



<table align="center">

<tr>

<td align="center" width="300">

<h1>5.232</h1>

<b>Imagens de treinamento</b>

</td>

<td align="center" width="300">

<h1>624</h1>

<b>Imagens de avaliação</b>

</td>

</tr>

</table>



| Conjunto | Normal | Pneumonia | Total |

| :--- | ---: | ---: | ---: |

| Treinamento | 1.349 | 3.883 | 5.232 |

| Avaliação | 234 | 390 | 624 |

| \*\*Total\*\* | \*\*1.583\*\* | \*\*4.273\*\* | \*\*5.856\*\* |



Os valores correspondem aos arquivos disponíveis e verificados durante a revisão de 2026.



O TCC original registra uma imagem adicional de pneumonia no conjunto de treinamento.



\## Metodologia



As imagens são redimensionadas para 64 × 64 pixels e normalizadas para o intervalo entre 0 e 1.



Durante o treinamento, são aplicadas técnicas de aumento de dados, incluindo rotação, espelhamento horizontal, deslocamento, cisalhamento e zoom.



```mermaid

flowchart TD

&#x20;   A\["Base de radiografias"] --> B\["Pré-processamento"]

&#x20;   B --> C\["Treinamento"]

&#x20;   B --> D\["Validação"]

&#x20;   C --> E\["Data Augmentation"]

&#x20;   E --> F\["Rede Neural Convolucional"]

&#x20;   F --> G\["Modelo treinado"]

&#x20;   G --> H\["Avaliação"]

&#x20;   D --> H

&#x20;   G --> I\["Classificação"]

&#x20;   I --> J\["Normal"]

&#x20;   I --> K\["Pneumonia"]



&#x20;   classDef principal fill:#7952A3,stroke:#65458C,color:#ffffff

&#x20;   classDef etapa fill:#EDE5F7,stroke:#9674C2,color:#302340



&#x20;   class A,F,G,I principal

&#x20;   class B,C,D,E,H,J,K etapa

```



\## Arquitetura da rede neural



A arquitetura utiliza duas camadas convolucionais, normalização em lote, MaxPooling e camadas densas, com Dropout para regularização.



```mermaid

flowchart TD

&#x20;   A\["Entrada: 64 × 64 × 3"]

&#x20;   A --> B\["Conv2D + BatchNorm + MaxPooling"]

&#x20;   B --> C\["Conv2D + BatchNorm + MaxPooling"]

&#x20;   C --> D\["Flatten: 6.272 características"]

&#x20;   D --> E\["Dense: 128 + Dropout 20%"]

&#x20;   E --> F\["Dense: 128 + Dropout 20%"]

&#x20;   F --> G\["Dense: 1 + Sigmoid"]



&#x20;   classDef principal fill:#7952A3,stroke:#65458C,color:#ffffff

&#x20;   classDef etapa fill:#EDE5F7,stroke:#9674C2,color:#302340



&#x20;   class A,G principal

&#x20;   class B,C,D,E,F etapa

```



<table align="center">

<tr>

<td align="center" width="250">

<h2>829.985</h2>

Parâmetros totais

</td>

<td align="center" width="250">

<h2>829.857</h2>

Parâmetros treináveis

</td>

<td align="center" width="250">

<h2>128</h2>

Parâmetros não treináveis

</td>

</tr>

</table>



\### Configuração do modelo



| Parâmetro | Configuração |

| :--- | :--- |

| Dimensões da entrada | 64 × 64 × 3 |

| Filtros convolucionais | 32 |

| Kernel | 3 × 3 |

| MaxPooling | 2 × 2 |

| Camadas densas | 128, 128 e 1 |

| Dropout | 20% |

| Funções de ativação | ReLU e Sigmoid |

| Otimizador | Adam |

| Função de perda | Binary Crossentropy |

| Épocas do treinamento original | 55 |

| Limiar de classificação | 0,5 |



\## Resultados experimentais



\### Reavaliação do modelo — 2026



O modelo salvo foi recuperado e avaliado novamente utilizando as 624 radiografias disponíveis, sem realizar um novo treinamento.



A metodologia de avaliação foi revisada para garantir o alinhamento entre as previsões e as classes reais.



<table align="center">

<tr>

<td align="center" width="300">

<h1>83,65%</h1>

<b>Acurácia</b>

</td>

<td align="center" width="300">

<h1>91,79%</h1>

<b>Sensibilidade</b>

</td>

</tr>

<tr>

<td align="center">

<h1>87,53%</h1>

<b>F1-score</b>

</td>

<td align="center">

<h1>0,9013</h1>

<b>AUC-ROC</b>

</td>

</tr>

</table>



| Métrica | Resultado |

| :--- | ---: |

| Acurácia | 83,65% |

| Precisão — Pneumonia | 83,64% |

| Sensibilidade | 91,79% |

| Especificidade | 70,09% |

| F1-score — Pneumonia | 87,53% |

| AUC-ROC | 0,9013 |

| Classificações corretas | 522 / 624 |



\### Matriz de confusão e curva ROC



<div align="center">



<img src="resultados/matriz\_confusao.png" width="48%" alt="Matriz de confusão"/>

<img src="resultados/curva\_roc.png" width="48%" alt="Curva ROC"/>



</div>



O modelo classificou corretamente 358 das 390 radiografias rotuladas como pneumonia e 164 das 234 radiografias normais.



\### Resultado histórico e revisão



| Avaliação | Acurácia |

| :--- | ---: |

| Resultado reportado no TCC de 2023 | 96,96% |

| Reavaliação do modelo em 2026 | 83,65% |



A diferença entre os resultados é apresentada de forma transparente. O histórico original de treinamento não está disponível para confirmar a origem exata da métrica de 96,96%.



O conjunto de avaliação foi utilizado durante a validação do treinamento original, portanto os resultados atuais não constituem uma avaliação independente.

O arquivo do modelo recuperado (`my_model.h5`) apresenta data de modificação de junho de 2025. Embora sua arquitetura corresponda à documentada no TCC de 2023, não foi possível confirmar se os pesos armazenados são exatamente os mesmos do treinamento realizado originalmente.


\## Classificação individual



O modelo também permite a classificação experimental de uma única radiografia.



| Amostra | Classe real | Classe prevista | Saída sigmoid |

| :--- | :--- | :--- | ---: |

| Amostra 01 | Normal | Normal | 0,0942 |

| Amostra 02 | Pneumonia | Pneumonia | 0,9485 |



A saída sigmoid representa uma pontuação do modelo, não uma probabilidade clínica validada.



\## Estrutura do projeto



```text

deteccao-pneumonia-cnn/

├── docs/

│   └── tcc\_2023.pdf

├── modelos/

│   └── my\_model.h5

├── original\_2023/

│   ├── rede neurais.py

│   ├── untitled1.py

│   └── resultados.csv

├── resultados/

│   ├── curva\_roc.png

│   ├── matriz\_confusao.png

│   ├── metricas.csv

│   └── previsoes\_reavaliadas.csv

├── src/

│   ├── avaliacao.py

│   ├── classificacao.py

│   └── treinamento.py

├── .gitignore

├── requirements.txt

└── README.md

```



\## Instalação e execução

A execução dos scripts de avaliação e classificação requer o arquivo `modelos/my_model.h5`. Os arquivos históricos, o documento acadêmico, o modelo treinado e os resultados individuais permanecem armazenados localmente enquanto suas permissões de distribuição são verificadas.

Ambiente testado: Windows, Python 3.10.22 e TensorFlow 2.16.2, utilizando CPU.



\### 1. Configuração do ambiente



```bash

conda create -n tcc-cnn python=3.10 -y

conda activate tcc-cnn

python -m pip install -r requirements.txt

```



\### 2. Organização da base de dados



Baixe as imagens diretamente da fonte original e organize os conjuntos conforme a estrutura abaixo.



```text

dados/

├── training/

│   ├── NORMAL/

│   └── PNEUMONIA/

└── test/

&#x20;   ├── NORMAL/

&#x20;   └── PNEUMONIA/

```



A base de imagens não é distribuída neste repositório.



\### 3. Avaliação do modelo salvo



```bash

python src/avaliacao.py

```



\### 4. Classificação individual



```bash

python src/classificacao.py "caminho/da/imagem.jpeg"

```



\### 5. Verificação da arquitetura



```bash

python src/treinamento.py --verificar

```



\### 6. Novo treinamento



```bash

python src/treinamento.py --epocas 55

```



Os novos treinamentos são armazenados separadamente, preservando o modelo recuperado.



A arquitetura e um lote de treinamento foram testados durante a revisão de 2026. Um novo treinamento completo ainda não foi realizado.



\## Limitações e trabalhos futuros



\- Desequilíbrio entre as classes da base de dados.

\- Ausência de avaliação com um conjunto independente.

\- Comparação com outras arquiteturas de redes neurais.

\- Aplicação de técnicas de interpretabilidade, como Grad-CAM.

\- Investigação de estratégias para melhorar a especificidade.



\## Documentação acadêmica



\*\*Título original:\*\* A utilização de redes neurais convolucionais para a identificação de doenças respiratórias em radiografias de tórax.



\*\*Instituição:\*\* Universidade Federal Rural do Semi-Árido — UFERSA.



\*\*Curso:\*\* Bacharelado em Ciência e Tecnologia.



\*\*Ano:\*\* 2023.



\### Referência



GUILHERMINO, Stheffany da Câmara; SILVA, Paulo César Linhares da; DUARTE, Suene Campos. A utilização de redes neurais convolucionais para a identificação de doenças respiratórias em radiografias de tórax. UFERSA, 2023.



\---



<div align="center">



<sub>Projeto de finalidade acadêmica, científica e experimental. Não validado para diagnóstico clínico.</sub>



</div>




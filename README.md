# Titanic: previsão de sobrevivência

Modelo de classificação que prevê quais passageiros do Titanic sobreviveram, feito para a competição [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) do Kaggle. O projeto cobre o processo completo: análise exploratória, engenharia de atributos, comparação com baselines e validação cruzada sem vazamento de dados.

**Resultado:** 83,6% de acurácia na validação cruzada (5 folds), contra 78,7% da regra "só as mulheres sobrevivem".

![Comparação de modelos](images/comparacao_modelos.png)

## Principais descobertas

- **Sexo é o fator decisivo:** 74% das mulheres sobreviveram, contra 19% dos homens. É também, de longe, a variável mais importante para o modelo.
- **Classe e sexo interagem:** mulheres da 1ª e da 2ª classe sobreviveram mais de 90%; na 3ª classe, 50%.
- **O título no nome é informativo:** `Master` (meninos) teve 57,5% de sobrevivência, contra 15,7% de `Mr` (homens adultos), uma diferença que a coluna `Sex` sozinha não captura.
- **Porto de embarque é uma variável de confusão:** quem embarcou em Cherbourg sobreviveu mais (55% contra 34% em Southampton), mas metade desses passageiros era da 1ª classe.

![Taxa de sobrevivência por sexo, porto de embarque e classe](images/sobrevivencia_categoricas.png)

## Abordagem

1. **Diagnóstico inicial:** tipos, valores ausentes, duplicatas, cardinalidade e distribuição do alvo.
2. **Análise exploratória** univariada e multivariada, com as conclusões escritas após cada etapa.
3. **Engenharia de atributos:** `Title` (extraído do nome) e `FamilySize` (`SibSp + Parch + 1`).
4. **Pré-processamento em `Pipeline` + `ColumnTransformer`** (imputação e one-hot encoding), ajustado dentro de cada fold para não vazar informação da validação.
5. **Comparação com baselines** (classe majoritária e regra do gênero) e com uma Regressão Logística.
6. **Ajuste de hiperparâmetros** da Random Forest com `GridSearchCV`.
7. **Importância das variáveis por permutação**, calculada nos folds de validação.

## Resultados

| Modelo | Acurácia (CV, 5 folds) |
|---|---|
| Random Forest ajustada | 83,6% ± 0,7 |
| Random Forest (parâmetros iniciais) | 83,3% ± 1,1 |
| Regressão Logística | 82,8% ± 1,3 |
| Regra: só mulheres sobrevivem | 78,7% ± 1,9 |
| Maioria: ninguém sobrevive | 61,6% ± 0,2 |

O ajuste de hiperparâmetros rendeu só 0,3 ponto percentual, dentro da variação entre folds. Neste problema, os atributos pesam mais que o ajuste fino do modelo.

![Importância das variáveis por permutação](images/importancia_variaveis.png)

## Como executar

Requer Python 3.11 ou superior.

```bash
pip install -r requirements.txt
```

Baixe os dados da competição para a pasta `data/`, pela [página de dados do Kaggle](https://www.kaggle.com/competitions/titanic/data) ou pela [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
kaggle competitions download -c titanic -p data
unzip data/titanic.zip -d data
```

Depois abra `titanic.ipynb` no Jupyter ou no VS Code e execute todas as células. O arquivo `submission.csv` é gerado na raiz do projeto.

O notebook também roda direto no Kaggle: ele encontra os dados em `/kaggle/input` automaticamente.

## Estrutura

```
├── data/               # dados da competição (não versionados, ver "Como executar")
├── images/             # gráficos usados neste README
├── titanic.ipynb       # análise exploratória, modelagem e submissão
├── requirements.txt
└── README.md
```

## Próximos passos

- Imputar `Age` pela mediana de cada título, em vez da mediana global.
- Testar a remoção de `SibSp` e `Parch`, que ficaram com importância nula.
- Extrair o deque da coluna `Cabin` e o tamanho dos grupos que compartilham o mesmo `Ticket`.
- Testar gradient boosting e combinações de modelos.
- Usar validação cruzada aninhada para estimar sem viés o desempenho do modelo ajustado.

## Tecnologias

Python, pandas, NumPy, scikit-learn, Matplotlib e seaborn.

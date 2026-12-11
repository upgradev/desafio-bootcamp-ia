# Detecção de Fraude em Transações de Cartão de Crédito

Projeto prático de Ciência de Dados e Machine Learning focado na detecção de fraudes em transações reais de cartão de crédito, cobrindo da exploração dos dados à explicabilidade do modelo com **SHAP**.

> **Base de dados:** carregada diretamente da URL oficial (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), sem armazenar o arquivo CSV localmente para respeitar o limite de tamanho do GitHub.

---

## 1. O Problema e o Impacto do Desbalanceamento

O conjunto de dados contém **284.807 transações** e **31 colunas**:
- `Time`: tempo decorrido (em segundos) desde a primeira transação registrada.
- `V1` a `V28`: componentes numéricas transformadas via **PCA** para proteção de privacidade.
- `Amount`: valor da transação.
- `Class`: variável alvo (`0` = transação normal, `1` = fraude).

A distribuição das classes é extremamente desbalanceada:
- **Normais (`Class = 0`)**: **284.315** transações (**99,8273%**)
- **Fraudes (`Class = 1`)**: **492** transações (**0,1727%**)

### Por que a acurácia engana?
Um modelo trivial que classificasse **todas** as transações como normais alcançaria **99,83% de acurácia**, mas teria **0% de Recall** na classe fraudulenta — falhando completamente no objetivo do negócio.

Por isso, a avaliação é centrada na **classe de fraude (`Class = 1`)**:
- **Recall (Sensibilidade)**: fração das fraudes reais corretamente identificadas (reduz perdas financeiras).
- **Precisão (Precision)**: fração das transações sinalizadas como fraude que realmente são fraudes (reduz bloqueios indevidos de clientes legítimos).
- **F1-Score**: equilíbrio harmônico entre Precisão e Recall.
- **PR-AUC (Average Precision)**: mais informativa que a **ROC-AUC** neste cenário, pois a ROC é diluída pelo volume massivo de verdadeiros negativos (`85.295` no conjunto de teste).

---

## 2. Preparação dos Dados

1. **Verificação de integridade**: `0` valores ausentes em todo o dataset (`284.807 x 31`).
2. **Transformação logarítmica**: criação de `Amount_log = np.log1p(df["Amount"])` para suavizar a assimetria à direita dos valores monetários (que variam de `0` a `25.691,16`).
3. **Remoção da coluna redundante**: exclusão de `Amount` bruto antes da modelagem, mantendo `Time`, `V1`–`V28` e `Amount_log` (`30` features).
4. **Divisão estratificada**: `train_test_split(..., test_size=0.30, stratify=y, random_state=42)`, resultando em:
   - **Treino**: `199.364` transações (`0,1725%` de fraudes).
   - **Teste**: `85.443` transações (`0,1732%` de fraudes, sendo `148` fraudes reais e `85.295` normais).
5. **Prevenção de vazamento de dados (*Data Leakage*)**: o `StandardScaler` e as técnicas de reamostragem (**Undersampling 1:1** e **SMOTE**) foram encapsulados em `Pipeline` / `imblearn.pipeline.Pipeline` para serem ajustados **apenas nos dados de treino**, mantendo o conjunto de teste real intacto.

---

## 3. Comparação entre os Modelos (Classe de Fraude `1`)

Resultados obtidos no conjunto de teste real (`85.443` transações, `148` fraudes):

| Modelo / Estratégia | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost (`scale_pos_weight=10`, thr=0.5)** | **0.9426** | 0.7770 | **0.8519** | 0.9687 | **0.8397** |
| **XGBoost (`scale_pos_weight=10`, thr=0.3)** | 0.9070 | 0.7905 | 0.8448 | 0.9687 | **0.8397** |
| **Random Forest (`class_weight=balanced`, thr=0.5)** | 0.7312 | 0.7905 | 0.7597 | **0.9784** | 0.7911 |
| Logistic Regression (Baseline, thr=0.5) | 0.8598 | 0.6216 | 0.7216 | 0.9566 | 0.7095 |
| Logistic Regression (thr=0.3) | 0.7951 | 0.6554 | 0.7185 | 0.9566 | 0.7095 |
| **XGBoost Tunado (`GridSearchCV`, thr=0.5)** | 0.5212 | 0.8311 | 0.6406 | 0.9655 | 0.6720 |
| Random Forest (`SMOTE`, thr=0.5) | 0.4639 | 0.8243 | 0.5937 | 0.9727 | 0.7859 |
| **Random Forest (`class_weight=balanced`, thr=0.3)** | 0.4562 | 0.8446 | 0.5924 | **0.9784** | 0.7911 |
| XGBoost Tunado (`GridSearchCV`, thr=0.3) | 0.3623 | 0.8446 | 0.5071 | 0.9655 | 0.6720 |
| Random Forest (`Undersampling 1:1`) | 0.0794 | **0.8784** | 0.1457 | 0.9743 | 0.6932 |
| Logistic Regression (`class_weight=balanced`) | 0.0648 | 0.8716 | 0.1206 | 0.9677 | 0.7022 |
| Logistic Regression (`SMOTE`) | 0.0620 | 0.8716 | 0.1159 | 0.9669 | 0.7061 |
| Logistic Regression (`Undersampling 1:1`) | 0.0584 | **0.8784** | 0.1095 | 0.9710 | 0.5471 |

### Principais conclusões da comparação
- **Undersampling vs SMOTE vs Pesos de Classe**: o *Undersampling 1:1* maximizou o Recall (`0.8784`), mas gerou excesso de falsos positivos no teste real (Precisão entre `5,8%` e `7,9%`). O *SMOTE* no Random Forest melhorou bastante a Precisão (`0.4639`) mantendo Recall alto (`0.8243`), porém os métodos baseados em **pesos de classe** (`class_weight='balanced'` e `scale_pos_weight`) atingiram o melhor equilíbrio global sem descartar transações normais nem criar dados sintéticos.
- **GridSearchCV (`scoring='recall'`)**: escolheu `learning_rate=0.05`, `max_depth=3`, `n_estimators=100` e `scale_pos_weight=50` (Recall médio em CV = `0.8605`), elevando o Recall no teste para `0.8311`, porém com queda de Precisão (`0.5212`) pelo peso `50`.

---

## 4. Limiar de Decisão Escolhido e Explicabilidade com SHAP

### Escolha do Limiar de Decisão
A comparação entre os limiares `0.5` e `0.3` demonstrou claramente o trade-off de negócio:
- No **Random Forest (`class_weight='balanced'`)**, reduzir o limiar para `0.3` elevou o Recall de `0.7905` para `0.8446`, reduzindo a Precisão de `0.7312` para `0.4562`.
- No **XGBoost (`scale_pos_weight=10`)**, reduzir o limiar de `0.5` para **`0.3`** aumentou o Recall de `0.7770` para **`0.7905`**, preservando uma Precisão muito alta (**`0.9070`**) e F1-Score de **`0.8448`** (com PR-AUC de **`0.8397`**) — sendo a opção recomendada para produção quando se busca capturar mais fraudes sem gerar sobrecarga de falsos bloqueios. Já se a prioridade absoluta for máxima cobertura de fraudes mesmo com revisão manual, o **Random Forest (`balanced`, `thr=0.3`)** ou o **XGBoost Tunado (`thr=0.5`)** entregam `83,1%` a `84,5%` de Recall.

### O que o SHAP mostrou
Aplicando `shap.TreeExplainer` sobre o modelo XGBoost otimizado em uma amostra estratificada do conjunto de teste (`2.000` transações, incluindo todas as `148` fraudes):
- **Variáveis de maior impacto global (`|SHAP|`)**: **`V14`** (`1.1311`), **`V4`** (`0.9746`), **`V10`** (`0.3242`), **`V12`** (`0.3064`) e **`V17`** (`0.1326`), seguidas por `V21` (`0.1043`), `Amount_log` (`0.0875`), `V25`, `V11` e `V20`.
- **Explicação local (Waterfall)**:
  - Em uma **fraude real** (índice `18809`, probabilidade prevista `0.9926`), os principais fatores que empurraram a decisão para fraude foram **`V14`** (`+3.1744`), **`V17`** (`+1.3136`), **`V10`** (`+0.8698`), **`V21`** (`+0.8502`) e **`V12`** (`+0.8122`).
  - Em uma **transação normal** (índice `112310`, probabilidade prevista `0.0015`), **`V4`** (`-1.8740`), **`V14`** (`-1.2037`), **`V12`** (`-0.3241`) e **`V11`** (`-0.1330`) reduziram fortemente a probabilidade de fraude.

---

## 5. O que foi mudado em relação ao pipeline da Expert

Em relação ao fluxo original da aula, foram implementadas as seguintes evoluções e correções técnicas:
1. **Eliminação de *data leakage***: no fluxo original, `StandardScaler` e `SMOTE` eram aplicados antes ou fora do `Pipeline` (no dataset completo). Aqui, todo pré-processamento e reamostragem acontece **exclusivamente dentro do treino** via `Pipeline` / `ImbPipeline`.
2. **Remoção de `Amount` bruto e correção do `ConvergenceWarning`**: manter `Time` sem escala e `Amount` redundante junto a `Amount_scaled` causava falha de convergência na Regressão Logística. Com `Pipeline(StandardScaler -> LogisticRegression)` sobre `Time`, `V1..V28` e `Amount_log`, o modelo converge sem avisos.
3. **Avaliação completa de Undersampling e SMOTE**: além de gerar as amostras balanceadas, os modelos foram treinados e comparados pelo Recall, Precisão, F1, ROC-AUC e PR-AUC sobre o mesmo conjunto de teste real desbalanceado.
4. **Random Forest em `Pipeline` com ajuste de limiar**: inclusão do `RandomForestClassifier` no `Pipeline` com análise contínua de limiares (`0.05` a `0.95`) e comparação explícita `0.5` vs `0.3`.
5. **GridSearchCV ampliado e corrigido**: remoção do parâmetro inválido `use_label_encodeer` no `XGBClassifier`, ampliação da grade (`max_depth`, `n_estimators`, `learning_rate`, `scale_pos_weight`) com validação cruzada estratificada (`StratifiedKFold`, `cv=3`) e `scoring="recall"`.
6. **Explicabilidade avançada com SHAP**: adição de gráficos globais (`bar` e `beeswarm`) e locais (`waterfall`) para interpretar decisões individuais do modelo, complementando o gráfico de `feature_importances_`.

---

## Estrutura do Repositório

- [`Desafio.ipynb`](Desafio.ipynb): notebook completo com todas as células executadas e saídas (tabelas, curvas ROC/PR, matrizes de confusão e gráficos SHAP) preservadas.
- [`libs.txt`](libs.txt): lista de dependências Python utilizadas no ambiente virtual (`venv`).
- [`README.md`](README.md): documentação do projeto, metodologia, resultados e comparações.

## Como Executar Localmente

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r libs.txt
jupyter notebook Desafio.ipynb
```

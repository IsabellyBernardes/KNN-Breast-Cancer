# Importa o dataset e o numpy para exploração
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import numpy as np

# Carrega a base de dados Breast Cancer Wisconsin
dados = load_breast_cancer()

# Separa atributos (X) e rótulos (y)
X = dados.data    # matriz com os 30 atributos de cada amostra
y = dados.target   # vetor com o diagnóstico: 0 = maligno, 1 = benigno

# ----- Informações gerais da base -----
print("=" * 45)
print("INFORMAÇÕES GERAIS DA BASE")
print("=" * 45)
print(f"Número de instâncias : {X.shape[0]}")
print(f"Número de atributos  : {X.shape[1]}")
print(f"Classes              : {dados.target_names.tolist()}")

# ----- Mínimo e máximo de 3 atributos escolhidos -----
# Índices: mean perimeter = 2, mean area = 3, mean smoothness = 4
atributos = {
    "mean perimeter" : 2,
    "mean area"      : 3,
    "mean smoothness": 4,
}

print("\n" + "=" * 45)
print("MÍNIMO E MÁXIMO DE 3 ATRIBUTOS (ANTES DA NORMALIZAÇÃO)")
print("=" * 45)
for nome, idx in atributos.items():
    minimo = X[:, idx].min()   # menor valor na coluna inteira
    maximo = X[:, idx].max()   # maior valor na coluna inteira
    print(f"{nome:<20} min={minimo:>10.4f}   max={maximo:>10.4f}")

# =============================================
# ETAPA 6 — DIVISÃO TREINO/TESTE
# =============================================
# A divisão PRECISA vir antes da normalização para evitar data leakage:
# se normalizássemos a base inteira primeiro, os valores de min e max
# usados na fórmula conteriam informação do teste, "vazando" dados
# que o modelo não deveria conhecer.

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,     # 30% para teste, 70% para treino
    random_state=42,   # fixa a semente aleatória para reprodutibilidade
    stratify=y         # mantém a proporção das classes nos dois conjuntos
)

# ----- Verificação da divisão -----
print("\n" + "=" * 45)
print("DIVISÃO TREINO / TESTE")
print("=" * 45)
print(f"Instâncias no treino : {X_train.shape[0]}")
print(f"Instâncias no teste  : {X_test.shape[0]}")

# Verifica se o stratify funcionou: as proporções devem ser parecidas
# (y=1 significa benigno, então .mean() dá a fração de benignos)
print(f"\nProporção de benignos na base toda : {y.mean():.4f}")
print(f"Proporção de benignos no treino    : {y_train.mean():.4f}")
print(f"Proporção de benignos no teste     : {y_test.mean():.4f}")

# Importa o dataset e o numpy para exploração
from sklearn.datasets import load_breast_cancer
import numpy as np

# Carrega a base de dados Breast Cancer Wisconsin
dados = load_breast_cancer()

# Separa atributos (X) e rótulos (y)
X = dados.data    # matriz com os 30 atributos de cada amostra
y = dados.target  # vetor com o diagnóstico: 0 = maligno, 1 = benigno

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
print("MÍNIMO E MÁXIMO DE 3 ATRIBUTOS")
print("=" * 45)
for nome, idx in atributos.items():
    minimo = X[:, idx].min()   # menor valor na coluna inteira
    maximo = X[:, idx].max()   # maior valor na coluna inteira
    print(f"{nome:<20}  min={minimo:>10.4f}   max={maximo:>10.4f}")

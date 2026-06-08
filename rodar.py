"""
Orquestra process.py + label.py + minmaxscaler.py + onehot.py
para o dataset de inadimplência de cartão de crédito.
"""

# importa as classes dos seus módulos
from process       import ProcessadorDadosCompleto, ClassificadorAutomatico
from onehot        import OneHotEncoderProcessor
from minmaxscaler  import MinMaxScalerProcessor
from label         import LabelEncoderProcessor

import pandas as pd
import numpy as np
import warnings
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')


# CONFIGURAÇÕES — ALTERAR APENAS ESTAS LINHAS
CAMINHO_CSV  = 'default_of_credit_card_clients.csv'   # arquivo na mesma pasta
COLUNA_ALVO  = 'default payment next month'
SEPARADOR    = ';'



#1 Carregar dados
df = pd.read_csv(CAMINHO_CSV, sep=SEPARADOR)
print(f"\n[1/5] Dados: {df.shape[0]:,} clientes × {df.shape[1]} colunas")

# Limpar espaços (só objct)
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].str.strip()


# DECISÕES JUSTIFICADAS PELA DOCUMENTAÇÃO:
#
# ID          → REMOVE (identificador, sem poder preditivo)
# SEX/EDUCATION/MARRIAGE → OneHot (categóricas nominais)
# PAY_0..PAY_6 → OneHot (NÃO são contínuos: -2=sem uso, -1=pago em dia,
#                 1-8=meses de atraso; relação não-linear com default)
# LIMIT_BAL, AGE, BILL_AMT*, PAY_AMT* → MinMaxScaler (contínuas)
# LabelEncoder → NÃO usado aqui (introduziria ordem falsa nas nominais)

df = df.drop(columns=['ID'])

PAY_COLS     = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
CAT_ONEHOT   = ['SEX','EDUCATION','MARRIAGE'] + PAY_COLS
NUM_COLS     = ['LIMIT_BAL','AGE',
                'BILL_AMT1','BILL_AMT2','BILL_AMT3',
                'BILL_AMT4','BILL_AMT5','BILL_AMT6',
                'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3',
                'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

#PAY cols precisam ser string para o Onehot
for col in PAY_COLS:
    df[col] = df[col].astype(str)

X_raw = df.drop(columns=[COLUNA_ALVO])
y     = df[COLUNA_ALVO]

print(f"\n[2/5] Pré-processamento")
print(f"   OneHot  : {CAT_ONEHOT}")
print(f"   MinMax  : {NUM_COLS}")

#3. Aplicar encoders usando modulos

onehot_encoders = {}
X_proc = X_raw.copy()

for col in CAT_ONEHOT:
    enc     = OneHotEncoderProcessor()          #onehot.py
    encoded = enc.fit_transform(X_proc, col)
    X_proc  = X_proc.drop(columns=[col])
    X_proc  = pd.concat([X_proc, encoded], axis=1)
    onehot_encoders[col] = enc

scaler = MinMaxScalerProcessor()                #minmaxscaler.py
X_proc = scaler.fit_transform(X_proc, columns=NUM_COLS)

# LabelEncoder seria usado em colunas com muitas categorias texto (>10 únicos)
label_enc = LabelEncoderProcessor()            # instanciado, não aplicado
print(f"   Shape final: {X_proc.shape}")

#4. SMOTE + Split
X_train, X_test, y_train, y_test = train_test_split(
    X_proc, y, test_size=0.2, random_state=42, stratify=y)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print(f"   SMOTE aplicado — treino: {X_train_bal.shape[0]:,} amostras balanceadas")

# 5. Treinar usando ClassificadorAutomatico do process
print(f"\n[3/5] Treinamento (ClassificadorAutomatico de process.py)")

# Sobrescreve definir_modelos para usar apenas 3 modelos rápidos
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

clf = ClassificadorAutomatico(random_state=42)
clf.modelos_config = {
    "Random Forest": {
        "modelo": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [8, 12, None],
            "min_samples_leaf": [1, 2],
            "class_weight": ["balanced", None]
        }
    },
    "Gradient Boosting": {
        "modelo": GradientBoostingClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0]
        }
    },
    "Logistic Regression": {
        "modelo": LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1),
        "params": {
            "C": [0.1, 1, 10],
            "class_weight": ["balanced", None],
            "solver": ["saga"]
        }
    }
}

# Usando os métodos do ClassificadorAutomatico
clf.otimizar_hiperparametros(X_train_bal, y_train_bal)
clf.avaliar_modelos(X_train_bal, y_train_bal)
clf.plotar_comparacao(salvar=True)
clf.treinar_final(X_train_bal, y_train_bal)

# 6. Avaliação no teste
from sklearn.metrics import classification_report, roc_auc_score
print(f"\n[4/5] Avaliação no conjunto de teste (hold-out 20%)")
y_pred  = clf.melhor_modelo.predict(X_test)
y_proba = clf.melhor_modelo.predict_proba(X_test)[:, 1]
print(f"   ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
print(classification_report(y_test, y_pred,
      target_names=['Adimplente','Inadimplente']))

#7- Salvar tudo
print(f"[5/5] Salvando artefatos")

from pathlib import Path
Path("artefatos").mkdir(exist_ok=True)

clf.salvar_modelo('artefatos/melhor_modelo.pkl')

from pickle import dump
bundle = {
    'onehot_encoders': onehot_encoders,
    'scaler'         : scaler,
    'label_enc'      : label_enc,
    'cat_onehot_str'  : ['SEX', 'EDUCATION', 'MARRIAGE'],
    'cat_onehot_pay'  : PAY_COLS,
    'num_cols'       : NUM_COLS,
    'feature_names'  : list(X_proc.columns),
    'best_name'      : clf.melhor_nome
}
dump(bundle, open('artefatos/preprocessors.pkl', 'wb'))
print("   Artefatos salvos em ./artefatos/")


print(f"---CONCLUÍDO: {clf.melhor_nome}  |  Execute inferencia.py para predições")

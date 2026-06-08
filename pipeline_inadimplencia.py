"""
BANCO AGORAVAI — SISTEMA DE PREDIÇÃO DE INADIMPLÊNCIA
Pipeline corrigido conforme documentação oficial do dataset
"""

import sys
sys.path.insert(0, '/home/claude')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
from pickle import dump, load
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score,
                              ConfusionMatrixDisplay, roc_curve, auc)
from imblearn.over_sampling import SMOTE

from onehot import OneHotEncoderProcessor
from minmaxscaler import MinMaxScalerProcessor

warnings.filterwarnings('ignore')

CSV_PATH = '/mnt/user-data/uploads/default_of_credit_card_clients.csv'
TARGET   = 'default payment next month'

print("=" * 65)
print("  BANCO AGORAVAI — PREDIÇÃO DE INADIMPLÊNCIA")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# 1. CARREGAMENTO
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_PATH, sep=';')
print(f"\n[1/6] Dados carregados: {df.shape[0]:,} clientes × {df.shape[1]} colunas")

# Limpar espaços nas strings
for col in df.select_dtypes(include=['object', 'str']).columns:
    df[col] = df[col].str.strip()

# ─────────────────────────────────────────────────────────────────────────────
# 2. ANÁLISE DAS COLUNAS INIMIGAS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[2/6] Identificação e tratamento de colunas problemáticas")

# ── COLUNA INIMIGA 1: ID ──────────────────────────────────────────────────────
# Identificador sequencial sem poder preditivo → REMOVE
df = df.drop(columns=['ID'])
print("   ✗ ID removido (identificador sem poder preditivo)")

# ── COLUNA INIMIGA 2: SEX, EDUCATION, MARRIAGE (strings categóricas) ─────────
# ATENÇÃO: as labels no CSV estão traduzidas incorretamente em relação à doc
# (ex: 'Middle School' tem 14k registros = deve ser 'Graduate School' da doc)
# Tratamento correto: OneHot NOMINAL — agnóstico ao mapeamento errado dos labels
CAT_ONEHOT_STR = ['SEX', 'EDUCATION', 'MARRIAGE']
print(f"   ⚠ {CAT_ONEHOT_STR} → OneHot (labels traduzidos incorretamente no CSV,")
print(f"     tratamento nominal é robusto a esse problema)")

# ── COLUNA INIMIGA 3: PAY_0..PAY_6 (pseudo-ordinal com categorias especiais) ──
# Documentação: -1=pago em dia, 1..8=meses de atraso
# No CSV: também aparece -2 (não documentado = sem uso do crédito)
# PROBLEMA: default rate NÃO é monotônico com o valor:
#   PAY_0=-2 → 13.2% | PAY_0=-1 → 16.8% | PAY_0=0 → 12.8% | PAY_0=1 → 33.9% | PAY_0=2 → 69.1%
# MinMaxScaler trataria -2 e -1 como "menores que 1" em escala contínua,
# mas a relação real não é linear → OneHot categórico é a escolha correta
PAY_COLS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
# Converter para string para usar o OneHotEncoderProcessor
for col in PAY_COLS:
    df[col] = df[col].astype(str)
CAT_ONEHOT_PAY = PAY_COLS
print(f"   ⚠ PAY_0..PAY_6 → OneHot categórico (relação não-linear com default,")
print(f"     valor -2 não documentado mas presente, -1/0 têm semântica especial)")

# ── Colunas verdadeiramente contínuas (MinMaxScaler) ─────────────────────────
NUM_COLS = ['LIMIT_BAL', 'AGE',
            'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
            'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
            'PAY_AMT1',  'PAY_AMT2',  'PAY_AMT3',
            'PAY_AMT4',  'PAY_AMT5',  'PAY_AMT6']
print(f"   ✓ {len(NUM_COLS)} colunas contínuas → MinMaxScaler")

# ─────────────────────────────────────────────────────────────────────────────
# 3. PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[3/6] Pré-processamento")

X_raw = df.drop(columns=[TARGET])
y     = df[TARGET]

print(f"   Target → 0 (adimplente): {(y==0).sum():,} | 1 (inadimplente): {(y==1).sum():,}")
print(f"   Proporção inadimplente: {y.mean():.1%}")

ALL_ONEHOT = CAT_ONEHOT_STR + CAT_ONEHOT_PAY
onehot_encoders = {}
X_proc = X_raw.copy()

for col in ALL_ONEHOT:
    enc = OneHotEncoderProcessor()
    encoded = enc.fit_transform(X_proc, col)
    X_proc  = X_proc.drop(columns=[col])
    X_proc  = pd.concat([X_proc, encoded], axis=1)
    onehot_encoders[col] = enc

# MinMaxScaler apenas nas contínuas
scaler = MinMaxScalerProcessor()
X_proc = scaler.fit_transform(X_proc, columns=NUM_COLS)

print(f"   Shape final das features: {X_proc.shape}  "
      f"({len(ALL_ONEHOT)} colunas → OneHot, {len(NUM_COLS)} → MinMax)")

# ─────────────────────────────────────────────────────────────────────────────
# 4. SPLIT + SMOTE (apenas no treino)
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_proc, y, test_size=0.2, random_state=42, stratify=y)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print(f"\n   SMOTE — treino balanceado: {X_train_bal.shape[0]:,} "
      f"({y_train_bal.value_counts().to_dict()})")
print(f"   Teste (distribuição original): {X_test.shape[0]:,}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. TREINO E SELEÇÃO DE MODELOS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[4/6] Treino e seleção de modelos (ROC-AUC)")

MODELOS = {
    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=2,
        class_weight='balanced', random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, random_state=42),
    'Logistic Regression': LogisticRegression(
        C=1.0, class_weight='balanced', max_iter=1000,
        solver='saga', random_state=42, n_jobs=-1)
}

resultados = {}
modelos_treinados = {}

for nome, mdl in MODELOS.items():
    print(f"\n   Treinando {nome}...")
    mdl.fit(X_train_bal, y_train_bal)
    yp   = mdl.predict_proba(X_test)[:, 1]
    rauc = roc_auc_score(y_test, yp)
    resultados[nome] = rauc
    modelos_treinados[nome] = mdl
    print(f"   ROC-AUC (hold-out): {rauc:.4f}")

best_name  = max(resultados, key=lambda n: resultados[n])
best_model = modelos_treinados[best_name]

print(f"\n   {'Modelo':<25} {'ROC-AUC':>10}")
print("   " + "─" * 36)
for n, v in sorted(resultados.items(), key=lambda x: -x[1]):
    star = " ★" if n == best_name else ""
    print(f"   {n:<25} {v:>10.4f}{star}")

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]
print(f"\n   Relatório completo — {best_name}:")
print(classification_report(y_test, y_pred,
      target_names=['Adimplente', 'Inadimplente']))

# ─────────────────────────────────────────────────────────────────────────────
# 6. GRÁFICOS
# ─────────────────────────────────────────────────────────────────────────────
print("[5/6] Gerando visualizações...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Banco AgoraVai — Predição de Inadimplência', fontsize=14, fontweight='bold')
cores = ['#4C72B0', '#DD8452', '#55A868']

# A) Comparativo de modelos
ax = axes[0, 0]
nomes = list(resultados.keys())
aucs  = [resultados[n] for n in nomes]
bars  = ax.bar(nomes, aucs, color=cores, edgecolor='black', width=0.5)
ax.set_ylim(0.55, 0.85)
ax.set_ylabel('ROC-AUC (hold-out 20%)')
ax.set_title('Comparação de Modelos')
for bar, v in zip(bars, aucs):
    w = '★ ' if nomes[bars.patches.index(bar)] == best_name else ''
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
            f"{w}{v:.4f}", ha='center', fontsize=10, fontweight='bold')
ax.axhline(y=max(aucs), color='red', linestyle='--', alpha=0.4)

# B) Curvas ROC
ax = axes[0, 1]
for i, (nm, mdl) in enumerate(modelos_treinados.items()):
    yp = mdl.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, yp)
    ra = auc(fpr, tpr)
    lw = 3 if nm == best_name else 1.5
    ax.plot(fpr, tpr, color=cores[i], lw=lw, label=f'{nm} (AUC={ra:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1)
ax.set_xlabel('Taxa de Falso Positivo')
ax.set_ylabel('Taxa de Verdadeiro Positivo')
ax.set_title('Curva ROC')
ax.legend(fontsize=9)

# C) Matriz de Confusão
ax = axes[1, 0]
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=['Adimplente', 'Inadimplente'],
    colorbar=False, ax=ax, cmap='Blues')
ax.set_title(f'Matriz de Confusão — {best_name}')

# D) Distribuição de Probabilidades (predict_proba)
ax = axes[1, 1]
mask0 = (y_test == 0).values
mask1 = (y_test == 1).values
ax.hist(y_proba[mask0], bins=40, alpha=0.6, color='steelblue',
        label='Adimplente (real)', density=True)
ax.hist(y_proba[mask1], bins=40, alpha=0.6, color='tomato',
        label='Inadimplente (real)', density=True)
ax.axvline(x=0.5, color='black', linestyle='--', lw=1.5, label='Limiar 0.5')
ax.set_xlabel('Score de Inadimplência (predict_proba)')
ax.set_ylabel('Densidade')
ax.set_title('Distribuição de Probabilidade por Classe')
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/resultado_modelos.png', dpi=150, bbox_inches='tight')
print("   resultado_modelos.png salvo")

# ─────────────────────────────────────────────────────────────────────────────
# 7. SALVAR ARTEFATOS
# ─────────────────────────────────────────────────────────────────────────────
print("[6/6] Salvando artefatos...")
os.makedirs('/home/claude/artefatos', exist_ok=True)

dump(best_model, open('/home/claude/artefatos/melhor_modelo.pkl', 'wb'))
bundle = {
    'onehot_encoders' : onehot_encoders,
    'scaler'          : scaler,
    'cat_onehot_str'  : CAT_ONEHOT_STR,
    'cat_onehot_pay'  : CAT_ONEHOT_PAY,
    'num_cols'        : NUM_COLS,
    'feature_names'   : list(X_proc.columns),
    'best_name'       : best_name
}
dump(bundle, open('/home/claude/artefatos/preprocessors.pkl', 'wb'))
dump({'X_test': X_test, 'y_test': y_test,
      'y_pred': y_pred, 'y_proba': y_proba,
      'resultados': resultados,
      'modelos': modelos_treinados},
     open('/home/claude/artefatos/test_data.pkl', 'wb'))

print(f"\n{'='*65}")
print(f"  PIPELINE CONCLUÍDO  —  Melhor modelo: {best_name}")
print(f"  ROC-AUC final (test): {resultados[best_name]:.4f}")
print(f"{'='*65}")
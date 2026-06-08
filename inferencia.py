"""
MÓDULO DE INFERÊNCIA
Prediz risco de inadimplencia com score + distribuição de probabilidade
"""

import sys, os
from pickle import load

# Sempre resolve caminhos relativos a este arquivo
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from onehot       import OneHotEncoderProcessor   # noqa: F401 (necessário para pickle)
from minmaxscaler import MinMaxScalerProcessor     # noqa: F401
from label        import LabelEncoderProcessor     # noqa: F401

import pandas as pd

# Carregar artefatos gerados pelo rodar.py 
_ARTEFATOS = os.path.join(_HERE, 'artefatos')

_MODEL  = load(open(os.path.join(_ARTEFATOS, 'melhor_modelo.pkl'),  'rb'))
_BUNDLE = load(open(os.path.join(_ARTEFATOS, 'preprocessors.pkl'),  'rb'))

_ONEHOT   = _BUNDLE['onehot_encoders']
_SCALER   = _BUNDLE['scaler']
_ALL_ONEHOT = _BUNDLE.get('cat_onehot', _BUNDLE.get('cat_onehot_str', []) + _BUNDLE.get('cat_onehot_pay', []))
_NUM      = _BUNDLE['num_cols']
_FEATURES = _BUNDLE['feature_names']
_MODEL_NM = _BUNDLE['best_name']


def _preprocess(df_input: pd.DataFrame) -> pd.DataFrame:
    #Reproduz exatamente o mesmo pipeline do rodar.py.
    df = df_input.copy()

    
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()

    
    pay_cols = [c for c in _ALL_ONEHOT if c.startswith('PAY')]
    for col in pay_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # OneHot
    for col in _ALL_ONEHOT:
        if col in df.columns:
            encoded = _ONEHOT[col].transform(df)
            df = df.drop(columns=[col])
            df = pd.concat([df, encoded], axis=1)

    # MinMaxScaler
    df = _SCALER.transform(df)

    # Garantir ordem
    df = df.reindex(columns=_FEATURES, fill_value=0)
    return df


def prever_cliente(dados: dict) -> dict:
    
    #Recebe um dicionário com os dados de um cliente e retorna:
    
    df_in   = pd.DataFrame([dados])
    df_proc = _preprocess(df_in)

    proba = _MODEL.predict_proba(df_proc)[0]
    pred  = int(_MODEL.predict(df_proc)[0])
    score = float(proba[1])
    risco = 'BAIXO' if score < 0.30 else ('MÉDIO' if score < 0.55 else 'ALTO')

    return {
        'classificacao': 'INADIMPLENTE' if pred == 1 else 'ADIMPLENTE',
        'score'        : round(score, 4),
        'risco'        : risco,
        'distribuicao' : {
            'adimplente'  : round(float(proba[0]), 4),
            'inadimplente': round(float(proba[1]), 4)
        }
    }


def prever_lote(df_clientes: pd.DataFrame) -> pd.DataFrame:
    
    #Inferência em lote.
    
    df_proc = _preprocess(df_clientes)
    probas  = _MODEL.predict_proba(df_proc)
    preds   = _MODEL.predict(df_proc)

    out = df_clientes.copy()
    out['score']         = probas[:, 1].round(4)
    out['classificacao'] = ['INADIMPLENTE' if p == 1 else 'ADIMPLENTE' for p in preds]
    out['risco']         = out['score'].apply(
        lambda s: 'BAIXO' if s < 0.30 else ('MÉDIO' if s < 0.55 else 'ALTO'))
    return out



# DEMONSTRAÇÃO — executar como script
if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    
    print(f"--- Inferência  Modelo: {_MODEL_NM}")
    

    perfis = {
        'BAIXO RISCO': {
            'LIMIT_BAL': 250000, 'SEX': 'F', 'EDUCATION': "Bachelor's Degree",
            'MARRIAGE': 'Married', 'AGE': 38,
            'PAY_0': -1, 'PAY_2': -1, 'PAY_3': -1,
            'PAY_4': -1, 'PAY_5': -1, 'PAY_6': -1,
            'BILL_AMT1': 8000,  'BILL_AMT2': 7500,  'BILL_AMT3': 7000,
            'BILL_AMT4': 6500,  'BILL_AMT5': 6000,  'BILL_AMT6': 5500,
            'PAY_AMT1':  8000,  'PAY_AMT2':  7500,  'PAY_AMT3':  7000,
            'PAY_AMT4':  6500,  'PAY_AMT5':  6000,  'PAY_AMT6':  5500,
        },
        'ALTO RISCO': {
            'LIMIT_BAL': 20000, 'SEX': 'M', 'EDUCATION': 'High School',
            'MARRIAGE': 'Married', 'AGE': 27,
            'PAY_0': 2, 'PAY_2': 2, 'PAY_3': 1,
            'PAY_4': 1, 'PAY_5': 0, 'PAY_6': 0,
            'BILL_AMT1': 19500, 'BILL_AMT2': 18800, 'BILL_AMT3': 17900,
            'BILL_AMT4': 17000, 'BILL_AMT5': 16200, 'BILL_AMT6': 15500,
            'PAY_AMT1':  300,   'PAY_AMT2':  300,   'PAY_AMT3':  300,
            'PAY_AMT4':  300,   'PAY_AMT5':  300,   'PAY_AMT6':  300,
        }
    }

    for label, cliente in perfis.items():
        r = prever_cliente(cliente)
        print(f"\n  ── {label} " + "─" * (45 - len(label)))
        print(f"  Classificação : {r['classificacao']}")
        print(f"  Score         : {r['score']:.2%}")
        print(f"  Faixa de Risco: {r['risco']}")
        print(f"  Distribuição  : Adimplente {r['distribuicao']['adimplente']:.2%}"
              f" | Inadimplente {r['distribuicao']['inadimplente']:.2%}")

    # Gráfico pizza
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle('Banco AgoraVai — Score de Inadimplência', fontsize=12, fontweight='bold')
    for ax, (label, cliente) in zip(axes, perfis.items()):
        r = prever_cliente(cliente)
        vals = [r['distribuicao']['adimplente'], r['distribuicao']['inadimplente']]
        wedges, texts, autotexts = ax.pie(
            vals, labels=['Adimplente', 'Inadimplente'],
            colors=['#2ecc71', '#e74c3c'], autopct='%1.1f%%',
            startangle=90, explode=(0, 0.08), textprops={'fontsize': 10})
        autotexts[1].set_fontweight('bold')
        cor = {'BAIXO': '#27ae60', 'MÉDIO': '#f39c12', 'ALTO': '#c0392b'}[r['risco']]
        ax.set_title(f"Perfil {label}\nScore: {r['score']:.2%}  |  Risco: {r['risco']}",
                     fontsize=10, color=cor, fontweight='bold')
    plt.tight_layout()
    plt.savefig('inferencia_exemplos.png', dpi=150, bbox_inches='tight')
    print("\n  Gráfico salvo: inferencia_exemplos.png")

    # Inferência em lote com 5 clientes reais
    df_orig = pd.read_csv(
        os.path.join(_HERE, 'default_of_credit_card_clients.csv'), sep=';')
    df_orig = df_orig.drop(columns=['ID'])
    # CORRIGIDO - só 'object'
    for c in df_orig.select_dtypes(include=['object']).columns:
        df_orig[c] = df_orig[c].str.strip()

    amostra = df_orig.drop(columns=['default payment next month']).head(5)
    real    = df_orig['default payment next month'].head(5).values
    lote    = prever_lote(amostra)

    print("\n  ── LOTE (5 clientes reais) " + "─" * 32)
    print(lote[['LIMIT_BAL','AGE','PAY_0','score','risco','classificacao']].to_string(index=False))
    print(f"\n  Target real: {real}")
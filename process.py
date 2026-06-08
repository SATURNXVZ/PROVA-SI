"""
SISTEMA AUTOMÁTICO DE PRÉ-PROCESSAMENTO E CLASSIFICAÇÃO
Funciona com qualquer base de dados CSV
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_validate
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from pickle import dump, load
import warnings
import os
import sys

warnings.filterwarnings('ignore')

# Importar módulos de pré-processamento  
from onehot import OneHotEncoderProcessor
from minmaxscaler import MinMaxScalerProcessor
from label import LabelEncoderProcessor


class ProcessadorDadosCompleto:
    #Classe adaptada do meu código para processar QUALQUER base
    
    def __init__(self):
        self.one_hot_encoder = OneHotEncoderProcessor()
        self.label_encoder = LabelEncoderProcessor()
        self.scaler = MinMaxScalerProcessor()
        self.numeric_columns = []
        self.one_hot_columns = []
        self.label_columns = []
        self.target_column = None
    
    def identificar_tipos_colunas(self, df, target_col=None):
        #Identifica automaticamente os tipos de cada coluna
        df_temp = df.copy()
        
        #remove a coluna alvo se for fornecida
        if target_col and target_col in df_temp.columns:
            df_temp = df_temp.drop(columns=[target_col])
        
        #colunas numéricas
        self.numeric_columns = df_temp.select_dtypes(include=[np.number]).columns.tolist()
        
        #colunas categóricas
        categorical_cols = df_temp.select_dtypes(include=['object', 'category']).columns.tolist()
        
        #separa OneHot (poucas categorias) vs Label (muitas categorias)
        self.one_hot_columns = []
        self.label_columns = []
        
        for col in categorical_cols:
            unique_count = df[col].nunique()
            #colunas com muitas categorias únicas (>10) viram Label Encoding
            #colunas com poucas categorias (≤10) viram One-Hot
            if unique_count <= 10:
                self.one_hot_columns.append(col)
            else:
                self.label_columns.append(col)
        
        for col in self.numeric_columns[:]:  #percorre cópia
            unique_count = df[col].nunique()
            if unique_count <= 10 and unique_count > 2:
                #pode ser uma categoria numérica (ex: 1,2,3)
                resposta = input(f"Coluna '{col}' tem {unique_count} valores únicos. "
                               f"Tratar como categórica? (s/n): ")
                if resposta.lower() == 's':
                    self.numeric_columns.remove(col)
                    self.one_hot_columns.append(col)
        
        return {
            'numeric': self.numeric_columns,
            'one_hot': self.one_hot_columns,
            'label': self.label_columns
        }
    
    def aplicar_one_hot_encoding(self, df):
        #Aplica One-Hot encoding nas colunas identificadas
        if not self.one_hot_columns:
            return df
        
        df_resultado = df.copy()
        
        for col in self.one_hot_columns:
            if col in df_resultado.columns:
                print(f" One-Hot: {col} ({df[col].nunique()} categorias)")
                encoded_data = self.one_hot_encoder.fit_transform(df_resultado, col)
                df_resultado = df_resultado.drop(col, axis=1)
                df_resultado = pd.concat([df_resultado, encoded_data], axis=1)
        
        return df_resultado
    
    def aplicar_label_encoding(self, df):
        #Aplica Label Encoding nas colunas identificadas
        if not self.label_columns:
            return df
        
        print(f" Label Encoding: {self.label_columns}")
        df_resultado = self.label_encoder.fit_transform(df, self.label_columns)
        return df_resultado
    
    def aplicar_min_max_scaler(self, df):
        #Aplica MinMaxScaler nas colunas numéricas
        if not self.numeric_columns:
            return df
        
        print(f" MinMaxScaler: {self.numeric_columns}")
        df_resultado = self.scaler.fit_transform(df)
        return df_resultado
    
    def processar(self, df, target_col=None):
        #pipeline completo de pré-processamento        
        self.target_column = target_col
        
        #identificar tipos
        tipos = self.identificar_tipos_colunas(df, target_col)
        
        print(f"\n ESTRUTURA IDENTIFICADA:")
        print(f"   Colunas numéricas: {len(tipos['numeric'])}")
        print(f"   One-Hot (≤10 cat): {len(tipos['one_hot'])}")
        print(f"   Label (>10 cat): {len(tipos['label'])}")
        
        if tipos['one_hot']:
            print(f"      → {tipos['one_hot']}")
        if tipos['label']:
            print(f"      → {tipos['label']}")
        
        print(f"\n  APLICANDO TRANSFORMAÇÕES:")
        
        df_processado = df.copy()
        
        # Aplica transformações na ordem correta
        df_processado = self.aplicar_one_hot_encoding(df_processado)
        df_processado = self.aplicar_label_encoding(df_processado)
        df_processado = self.aplicar_min_max_scaler(df_processado)
        
        print(f"\n PRÉ-PROCESSAMENTO CONCLUÍDO:")
        print(f"   Colunas originais: {len(df.columns)}")
        print(f"   Colunas finais: {len(df_processado.columns)}")
        
        
        return df_processado
    
    def salvar(self, caminho_base):
        #salva todos os processadores treinados
        os.makedirs(caminho_base, exist_ok=True)
        self.one_hot_encoder.save(f"{caminho_base}/one_hot_encoder.pkl")
        self.label_encoder.save(f"{caminho_base}/label_encoder.pkl")
        self.scaler.save(f"{caminho_base}/min_max_scaler.pkl")
        print(f"\n Processadores salvos em: {caminho_base}")


class ClassificadorAutomatico:
    #classe para treinar e comparar classificadores automaticamente
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.modelos = {}
        self.resultados = {}
        self.melhor_modelo = None
        self.melhor_nome = None
        self.scaler = None
    
    def definir_modelos(self):
        #define os modelos e hiperparâmetros para busca
        self.modelos_config = {
            "Random Forest": {
                "modelo": RandomForestClassifier(random_state=self.random_state),
                "params": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [5, 10, 20, None],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4]
                }
            },
            "Gradient Boosting": {
                "modelo": GradientBoostingClassifier(random_state=self.random_state),
                "params": {
                    "n_estimators": [100, 200],
                    "max_depth": [3, 5, 7],
                    "learning_rate": [0.05, 0.1, 0.2],
                    "subsample": [0.8, 1.0]
                }
            },
            "KNN": {
                "modelo": KNeighborsClassifier(),
                "params": {
                    "n_neighbors": [3, 5, 7, 9, 11, 15],
                    "weights": ["uniform", "distance"],
                    "metric": ["euclidean", "manhattan"]
                }
            }
        }
    
    def otimizar_hiperparametros(self, X, y):
        #otimiza hiperparâmetros para cada modelo
        print(" OTIMIZAÇÃO DE HIPERPARÂMETROS")
        
        self.definir_modelos()
        
        for nome, config in self.modelos_config.items():
            print(f"\n Otimizando {nome}...")
            
            busca = RandomizedSearchCV(
                estimator=config["modelo"],
                param_distributions=config["params"],
                n_iter=15,
                cv=5,
                scoring="f1_macro",
                verbose=0,
                n_jobs=-1,
                random_state=self.random_state
            )
            
            busca.fit(X, y)
            
            self.modelos[nome] = busca.best_estimator_
            print(f"   Melhores parâmetros: {busca.best_params_}")
            print(f"   Melhor F1-Score (CV): {busca.best_score_:.2%}")
    
    def avaliar_modelos(self, X, y):
        #Avalia modelos com cross-validation
        print("--- AVALIAÇÃO DOS MODELOS (10-FOLD CV) ---")
        
        metricas = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
        
        for nome, modelo in self.modelos.items():
            scores = cross_validate(
                modelo, X, y,
                scoring=metricas,
                cv=10,
                n_jobs=-1,
                verbose=0
            )
            
            self.resultados[nome] = {
                "Acurácia": scores["test_accuracy"].mean(),
                "Precisão": scores["test_precision_macro"].mean(),
                "Recall": scores["test_recall_macro"].mean(),
                "F1-Score": scores["test_f1_macro"].mean(),
                "Std": scores["test_accuracy"].std()
            }
        
        #exibir tabela
        print("\n{:<20} {:>10} {:>10} {:>10} {:>10} {:>12}".format(
            "Modelo", "Acurácia", "Precisão", "Recall", "F1-Score", "Std"
        ))
        print("-" * 72)
        
        for nome, r in self.resultados.items():
            print("{:<20} {:>9.2%} {:>9.2%} {:>9.2%} {:>9.2%} {:>11.4f}".format(
                nome, r["Acurácia"], r["Precisão"], r["Recall"], r["F1-Score"], r["Std"]
            ))
        
        #selecionar melhor modelo
        self.melhor_nome = max(self.resultados, key=lambda n: self.resultados[n]["F1-Score"])
        self.melhor_modelo = self.modelos[self.melhor_nome]
        
        print(f"\n MELHOR MODELO: {self.melhor_nome}")
        print(f"   F1-Score: {self.resultados[self.melhor_nome]['F1-Score']:.2%}")
    
    def plotar_comparacao(self, salvar=False):
        #gera gráfico comparativo dos modelos
        if not self.resultados:
            print("Nenhum resultado para plotar")
            return
        
        nomes = list(self.resultados.keys())
        acuracias = [r["Acurácia"] for r in self.resultados.values()]
        stds = [r["Std"] for r in self.resultados.values()]
        f1_scores = [r["F1-Score"] for r in self.resultados.values()]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Comparação de Classificadores", fontsize=14, fontweight="bold")
        
        #gráfico de barras com acurácia
        bars = axes[0].bar(nomes, acuracias, yerr=stds, capsize=6, 
                          color=['#4C72B0', '#DD8452', '#55A868'], edgecolor='black')
        axes[0].set_ylabel("Acurácia Média (10-fold CV)")
        axes[0].set_ylim(0.6, 1.0)
        axes[0].set_title("Acurácia com Desvio Padrão")
        
        for bar, val in zip(bars, acuracias):
            axes[0].text(bar.get_x() + bar.get_width()/2, val + 0.01,
                        f"{val:.2%}", ha="center", va="bottom", fontsize=10)
        
        #gráfico de barras com F1-Score
        bars2 = axes[1].bar(nomes, f1_scores, color=['#4C72B0', '#DD8452', '#55A868'], 
                           edgecolor='black')
        axes[1].set_ylabel("F1-Score Médio")
        axes[1].set_ylim(0.6, 1.0)
        axes[1].set_title("F1-Score por Modelo")
        
        for bar, val in zip(bars2, f1_scores):
            axes[1].text(bar.get_x() + bar.get_width()/2, val + 0.01,
                        f"{val:.2%}", ha="center", va="bottom", fontsize=10)
        
        plt.tight_layout()
        
        if salvar:
            plt.savefig("comparacao_modelos.png", dpi=150, bbox_inches='tight')
            print("gráfico salvo como 'comparacao_modelos.png'")
        
        plt.show()
    
    def treinar_final(self, X, y):
        #treina o melhor modelo com todos os dados
        if self.melhor_modelo is None:
            raise ValueError("Nenhum modelo foi treinado ainda")
        
        print(f"\n TREINAMENTO FINAL DO {self.melhor_nome}")
        self.melhor_modelo.fit(X, y)
        print(" Modelo final treinado com sucesso!")
    
    def salvar_modelo(self, caminho_modelo="modelo_final.pkl"):
        #salva o melhor modelo
        if self.melhor_modelo is None:
            raise ValueError("Nenhum modelo para salvar")
        
        dump(self.melhor_modelo, open(caminho_modelo, "wb"))
        print(f" Modelo salvo em: {caminho_modelo}")
    
    def carregar_modelo(self, caminho_modelo):
        #carrega um modelo salvo
        self.melhor_modelo = load(open(caminho_modelo, "rb"))
        print(f" Modelo carregado de: {caminho_modelo}")
        return self.melhor_modelo


def main():
    #função principal - FLUXO COMPLETO AUTOMATIZADO
    
    #  CONFIGURAÇÕES (APENAS O QUE PRECISA ALTERAR)
    #  ALTERE APENAS ESTAS DUAS LINHAS! 
    CAMINHO_CSV = r"C:\Users\VITORHENRIQUEDEMELO\Documents\PROVA-SI\default_of_credit_card_clients.csv"
    COLUNA_ALVO = "default payment next month"   #nome da coluna que quer prever
    
    
    #verificar se o arquivo existe
    if not os.path.exists(CAMINHO_CSV):
        print(f"\n ERRO: Arquivo não encontrado: {CAMINHO_CSV}")
        print("   Verifique o caminho e tente novamente.")
        return
    
    #1- CARREGAR DADOS
    print(f"\n Carregando arquivo: {os.path.basename(CAMINHO_CSV)}")
    df_original = pd.read_csv(CAMINHO_CSV, encoding='utf-8', sep=';')
    print(f"   Shape: {df_original.shape[0]} linhas × {df_original.shape[1]} colunas")
    
    # Verificar se coluna alvo existe
    if COLUNA_ALVO not in df_original.columns:
        print(f"\n ERRO: Coluna '{COLUNA_ALVO}' não encontrada!")
        print(f"   Colunas disponíveis: {list(df_original.columns)}")
        return
    
    #2- PRÉ-PROCESSAMENTO
    processador = ProcessadorDadosCompleto()
    
    #separar features (X) e target (y)
    X = df_original.drop(columns=[COLUNA_ALVO])
    y = df_original[COLUNA_ALVO]
    
    #verificar problema de classes desbalanceadas
    print(f"\n Distribuição das classes:")
    print(y.value_counts())
    
    if y.value_counts().min() / y.value_counts().max() < 0.5:
        print("\n  Classes desbalanceadas detectadas! Aplicando SMOTE...")
        smote = SMOTE(random_state=42)
        X_bal, y_bal = smote.fit_resample(X, y)
        print(f"  Após SMOTE: {y_bal.value_counts().to_dict()}")
    else:
        X_bal, y_bal = X, y
    
    #processar os dados (aplicar One-Hot, Label, MinMax)
    X_processado = processador.processar(X_bal, target_col=COLUNA_ALVO)
    
    #3- TREINAMENTO E COMPARAÇÃO DOS MODELOS
    classificador = ClassificadorAutomatico(random_state=42)
    
    #otimizar hiperparâmetros
    classificador.otimizar_hiperparametros(X_processado, y_bal)
    
    #avaliar modelos
    classificador.avaliar_modelos(X_processado, y_bal)
    
    #gráfico comparativo
    classificador.plotar_comparacao(salvar=True)
    
    #treinar modelo final
    classificador.treinar_final(X_processado, y_bal)
    
    #4- SALVAR TUDO
    #salvar processadores
    caminho_processadores = "processadores_treinados"
    processador.salvar(caminho_processadores)
    
    #salvar modelo
    nome_dataset = os.path.splitext(os.path.basename(CAMINHO_CSV))[0]
    classificador.salvar_modelo(f"{nome_dataset}_modelo.pkl")
    
    #5- TESTE RÁPIDO
    
    print("\n--- TESTE DE INFERÊNCIA ---")
    
    #usar primeira linha como exemplo
    exemplo = X.iloc[[0]]
    print(f"Exemplo de entrada:")
    for col, val in exemplo.iloc[0].items():
        print(f"   {col}: {val}")
    
    #processar exemplo
    exemplo_processado = processador.processar(exemplo.copy())
    predicao = classificador.melhor_modelo.predict(exemplo_processado)
    proba = classificador.melhor_modelo.predict_proba(exemplo_processado)
    
    print(f"\n Predição: {predicao[0]}")
    print(f" Probabilidades: Classe 0: {proba[0][0]:.2%} | Classe 1: {proba[0][1]:.2%}")
    
    print("\n PROCESSO CONCLUÍDO COM SUCESSO!")
    
    return processador, classificador


if __name__ == "__main__":
    processador, classificador = main()
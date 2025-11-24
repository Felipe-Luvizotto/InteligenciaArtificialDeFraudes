import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from utils import load_data, create_preprocessor, preprocess_features, load_preprocessor
import pandas as pd
import numpy as np

def train_and_save_models(X_train, y_train, model_version="v1.0"):
    """
    Treina dois modelos e um modelo de stacking, salvando-os.
    Retorna os modelos treinados.
    """
    print("Iniciando treinamento dos modelos...")

    # Modelo 1: Random Forest
    print("Treinando Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, f'model_rf_{model_version}.pkl')
    print(f"Random Forest treinado e salvo como model_rf_{model_version}.pkl")

    # Modelo 2: Gradient Boosting
    print("Treinando Gradient Boosting...")
    gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_model.fit(X_train, y_train)
    joblib.dump(gb_model, f'model_gb_{model_version}.pkl')
    print(f"Gradient Boosting treinado e salvo como model_gb_{model_version}.pkl")

    # Modelo de Stacking (usando os dois anteriores como estimadores base)
    print("Treinando Stacking Classifier...")
    estimators = [
        ('rf', rf_model),
        ('gb', gb_model)
    ]
    stacking_model = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(solver='liblinear'),
        cv=5,
        n_jobs=-1 # Usar todos os cores disponíveis
    )
    stacking_model.fit(X_train, y_train)
    joblib.dump(stacking_model, f'model_stacking_{model_version}.pkl')
    print(f"Stacking Classifier treinado e salvo como model_stacking_{model_version}.pkl")

    print("Treinamento de todos os modelos concluído.")
    return rf_model, gb_model, stacking_model

def load_models(model_version="v1.0"):
    """Carrega os modelos treinados."""
    try:
        rf_model = joblib.load(f'model_rf_{model_version}.pkl')
        gb_model = joblib.load(f'model_gb_{model_version}.pkl')
        stacking_model = joblib.load(f'model_stacking_{model_version}.pkl')
        print(f"Modelos carregados (versão {model_version}).")
        return rf_model, gb_model, stacking_model
    except FileNotFoundError:
        print(f"Erro: Modelos da versão {model_version} não encontrados. Certifique-se de treiná-los primeiro.")
        return None, None, None

def predict_fraud(model, X_data):
    """Faz previsões de fraude com um modelo dado."""
    y_pred = model.predict(X_data)
    y_proba = model.predict_proba(X_data)[:, 1] # Probabilidade da classe positiva (fraude)
    return y_pred, y_proba

if __name__ == "__main__":
    # Exemplo de uso para treinamento e salvamento
    file_path = './arquivos/transactions_train-v1.feather'
    df = load_data(file_path)
    
    if df is not None:
        # Separar features (X) e target (y) antes do pré-processamento para não perder 'is_fraud'
        X_raw = df.drop(columns=['is_fraud'], errors='ignore')
        y = df['is_fraud']

        # Criar e ajustar o pré-processador
        preprocessor = create_preprocessor(X_raw)
        X_processed = preprocess_features(X_raw, preprocessor, is_training=True)

        # Dividir os dados já pré-processados
        X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.3, random_state=42, stratify=y)

        # Treinar e salvar os modelos
        rf_model, gb_model, stacking_model = train_and_save_models(X_train, y_train, model_version="v1.0")

        # Exemplo de avaliação do modelo Stacking
        if stacking_model:
            y_pred, y_proba = predict_fraud(stacking_model, X_test)
            print("\n--- Avaliação do Stacking Classifier ---")
            print("Relatório de Classificação:")
            print(classification_report(y_test, y_pred))
            print(f"AUC-ROC Score: {roc_auc_score(y_test, y_proba):.4f}")
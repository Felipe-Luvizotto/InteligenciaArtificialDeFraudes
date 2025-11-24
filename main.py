import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import classification_report, roc_auc_score

def load_data(file_path):
    """Load data from a feather file."""
    return pd.read_feather(file_path)

def preprocess_data(df):
    """Preprocess the data by handling missing values and encoding categorical variables."""
    # Handle missing values
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    # Encode categorical variables
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype('category').cat.codes
    
    return df

def train_model(X_train, y_train):
    """
    Trains a StackingClassifier model.
    Base models: RandomForest, GradientBoosting, SVM, MLP
    Meta-model: LogisticRegression
    """
    
    # Base models
    estimators = [
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
        ('svm', SVC(probability=True, random_state=42)), # probability=True needed for .predict_proba
        ('mlp', MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=42))
    ]

    # Meta-model
    final_estimator = LogisticRegression(solver='liblinear', random_state=42)

    # Stacking Classifier
    stacking_model = StackingClassifier(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=5, # 5-fold cross-validation for training the meta-model
        n_jobs=-1 # Use all available cores for base models
    )
    
    print("Training Stacking Classifier...")
    stacking_model.fit(X_train, y_train)
    print("Stacking Classifier trained successfully!")
    
    return stacking_model

def predict_fraud(model, X_test):
    """Predicts fraud using the trained model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] # Probability of the positive class (fraud)
    return y_pred, y_proba

def calculate_profit(y_true, y_proba, tx_amount, cutoff):
    """
    Calcula o lucro total baseado no cutoff e nas regras de negócio.
    
    Regras:
    - Transação Legítima Aprovada (TN): +3% do valor (Profit)
    - Transação Fraudulenta Aprovada (FN): -100% do valor (Loss)
    - Transação Bloqueada (FP ou TP): 0 (Custo de oportunidade de 3% é ignorado para simplificação, 
      focando apenas no custo/lucro direto das decisões).
    """
    
    # 1. Decisão do modelo: 1 (Bloquear/Fraude) se proba >= cutoff, 0 (Aprovar/Legítima) caso contrário
    y_pred_at_cutoff = (y_proba >= cutoff).astype(int)
    
    # Criar um DataFrame de resultados
    results = pd.DataFrame({
        'y_true': y_true, 
        'y_pred': y_pred_at_cutoff,
        'tx_amount': tx_amount
    })
    
    # 2. Calcular o lucro para cada cenário (True Negative, False Negative, etc.)
    
    # TN: Legítima (0) e Predita Legítima (0) -> Aprovada. Lucro: +3% do valor
    tn_profit = results[(results['y_true'] == 0) & (results['y_pred'] == 0)]['tx_amount'] * 0.03
    
    # FN: Fraude (1) e Predita Legítima (0) -> Aprovada. Prejuízo: -100% do valor
    fn_loss = results[(results['y_true'] == 1) & (results['y_pred'] == 0)]['tx_amount'] * -1.00
    
    # TP / FP: Bloqueadas. Lucro: 0
    
    total_profit = (tn_profit.sum() + fn_loss.sum())
    
    return total_profit, len(fn_loss), len(tn_profit) # Retorna lucro, FNs (prejuízo) e TNs (lucro)

def optimize_cutoff(y_test, y_proba, X_test):
    """Encontra o cutoff que maximiza o lucro total."""
    
    # A coluna tx_amount deve estar disponível em X_test
    if 'tx_amount' not in X_test.columns:
        raise ValueError("X_test deve conter a coluna 'tx_amount' para cálculo financeiro.")
        
    tx_amount = X_test['tx_amount']
    
    # Testar cutoffs de 0.01 a 0.99
    cutoffs = np.linspace(0.001, 0.2, 200) # Começar com cutoffs baixos, comum em fraude
    best_profit = -np.inf
    best_cutoff = 0.5
    
    profit_curve = []
    
    for cutoff in cutoffs:
        profit, _, _ = calculate_profit(y_test, y_proba, tx_amount, cutoff)
        profit_curve.append((cutoff, profit))
        
        if profit > best_profit:
            best_profit = profit
            best_cutoff = cutoff
            
    return best_cutoff, best_profit, profit_curve
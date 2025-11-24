import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix
import numpy as np
import joblib
import os

def load_data(file_path):
    """Carrega os dados de um arquivo feather."""
    try:
        df = pd.read_feather(file_path)
        print(f"✓ Arquivo carregado com sucesso: {file_path}")
        return df
    except FileNotFoundError:
        print(f"✗ Erro: Arquivo não encontrado em '{file_path}'")
        print("Verifique se o caminho está correto e se o arquivo existe.")
        return None
    except Exception as e:
        print(f"✗ Erro ao carregar os dados: {e}")
        return None

def create_preprocessor(X):
    # Identificar colunas numéricas e categóricas (APENAS as features que restaram em X)
    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # Pipeline para features numéricas: Imputação -> Escala
    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')), 
        ('scaler', StandardScaler())
    ])

    # Pipeline para features categóricas: Imputação -> One-Hot Encoding
    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')), 
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Criar o ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_pipeline, numeric_features),
            ('cat', categorical_pipeline, categorical_features)
        ],
        remainder='drop' 
    )
    
    return preprocessor

def preprocess_features(df, preprocessor, is_training=False):
    """
    Aplica o pré-processamento nos dados.
    NOTA: O BLOCO DE REMOÇÃO DE COLUNAS FOI RETIRADO DESTA FUNÇÃO. 
    A remoção deve ser feita na Célula 4 do notebook.
    """
    if preprocessor is None:
        raise ValueError("❌ ERRO CRÍTICO: Preprocessor não pode ser None!")
    if df is None:
        raise ValueError("❌ ERRO: DataFrame de entrada é None!")
    if df.empty:
        raise ValueError("❌ ERRO: DataFrame de entrada está vazio!")
    
    df_copy = df.copy()
    
    # 🚨 BLOCLO REMOVIDO: Antigamente removia colunas como 'transaction_id' aqui. 
    # Agora a remoção é consolidada na Célula 4 do notebook.

    print(f"→ Shape antes do preprocessamento: {df_copy.shape}")
    print(f"→ Modo: {'TREINAMENTO (fit_transform)' if is_training else 'INFERÊNCIA (transform)'}")
    
    try:
        if is_training:
            print("→ Ajustando preprocessor aos dados...")
            X_processed = preprocessor.fit_transform(df_copy)
            
            # Salvar o preprocessor
            joblib.dump(preprocessor, 'preprocessor.pkl')
            print("✓ Preprocessor ajustado e salvo em 'preprocessor.pkl'")
        else:
            print("→ Transformando dados com preprocessor existente...")
            X_processed = preprocessor.transform(df_copy)
            print("✓ Dados transformados com sucesso")
        
        if X_processed is None:
            raise ValueError("❌ ERRO: Preprocessor retornou None!")
        
        print(f"✓ Shape após preprocessamento: {X_processed.shape}")
        print(f"✓ Tipo do resultado: {type(X_processed)}")
        
        return X_processed
    
    except Exception as e:
        print(f"\n❌ ERRO DURANTE O PRÉ-PROCESSAMENTO:")
        print(f"   Tipo do erro: {type(e).__name__}")
        print(f"   Mensagem: {str(e)}")
        print(f"\n   Informações de debug:")
        print(f"   - Shape do DataFrame: {df_copy.shape}")
        print(f"   - Colunas disponíveis: {df_copy.columns.tolist()}")
        print(f"   - Modo de treinamento: {is_training}")
        
        raise

def load_preprocessor(path='preprocessor.pkl'):
    """Carrega um pré-processador salvo."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Pré-processador não encontrado em '{path}'")
    
    try:
        print(f"→ Carregando preprocessor de '{path}'...")
        preprocessor = joblib.load(path)
        if preprocessor is None:
            raise ValueError(f"❌ Preprocessor carregado de '{path}' é None!")
        print(f"✓ Preprocessor carregado com sucesso")
        return preprocessor
    except FileNotFoundError:
        raise
    except Exception as e:
        raise Exception(f"❌ Erro ao carregar preprocessor de '{path}': {e}")

def save_preprocessor(preprocessor, filename='preprocessor.pkl'):
    """Salva o preprocessor em um arquivo."""
    if preprocessor is None:
        raise ValueError("❌ Não é possível salvar um preprocessor None!")
    
    try:
        joblib.dump(preprocessor, filename)
        print(f"✓ Pré-processador salvo em '{filename}'")
    except Exception as e:
        print(f"❌ Erro ao salvar preprocessor: {e}")
        raise

def calculate_financial_metrics(y_true, y_pred_proba, threshold=0.5, 
                                cost_fp=1000, benefit_tp=5000, cost_fn=2000):
    """Calcula métricas financeiras com base em custos e benefícios."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = cm[0, 0] if cm.shape[0] > 0 and cm.shape[1] > 0 else 0
        fp = cm[0, 1] if cm.shape[1] > 1 else 0
        fn = cm[1, 0] if cm.shape[0] > 1 else 0
        tp = cm[1, 1] if cm.shape == (2, 2) else 0
    
    total_cost_fp = fp * cost_fp
    total_benefit_tp = tp * benefit_tp
    total_cost_fn = fn * cost_fn
    net_gain = total_benefit_tp - total_cost_fp - total_cost_fn
    
    return {
        "True Positives (Fraudes Detectadas)": int(tp),
        "False Positives (Falsos Alarmes)": int(fp),
        "False Negatives (Fraudes Não Detectadas)": int(fn),
        "True Negatives (Legítimas Aprovadas)": int(tn),
        "Custo Total Falsos Positivos": float(total_cost_fp),
        "Benefício Total Verdadeiros Positivos": float(total_benefit_tp),
        "Custo Total Falsos Negativos": float(total_cost_fn),
        "Ganho Líquido": float(net_gain)
    }
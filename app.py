import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, render_template, jsonify, send_file
from flask_cors import CORS
from io import BytesIO
import traceback
import json
from datetime import datetime

app = Flask(__name__, template_folder='templates')
CORS(app)  # Permite requisições de qualquer origem
app.secret_key = 'super_secret_key_para_o_trabalho3'

# Configurações
MODEL_VERSION = 'v1.0'
STACKING_MODEL_PATH = f'model_stacking_{MODEL_VERSION}.pkl'
PREPROCESSOR_PATH = 'preprocessor.pkl'
BEST_CUTOFF = 0.5  

stacking_model = None
preprocessor = None
feature_names_train = None

# Carregamento dos modelos
try:
    stacking_model = joblib.load(STACKING_MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    
    if hasattr(preprocessor, 'feature_names_in_'):
        feature_names_train = list(preprocessor.feature_names_in_)
    
    print(f"✅ Modelo carregado: {STACKING_MODEL_PATH}")
    print(f"✅ Preprocessor carregado: {PREPROCESSOR_PATH}")
    if feature_names_train:
        print(f"✅ Features esperadas: {len(feature_names_train)}")
except Exception as e:
    print(f"❌ ERRO ao carregar modelos: {e}")
    traceback.print_exc()

def apply_feature_engineering(df):
    """Aplica feature engineering de datas"""
    df_copy = df.copy()
    
    date_columns = ['tx_datetime', 'tx_date']
    
    for col in date_columns:
        if col in df_copy.columns:
            df_copy[col] = pd.to_datetime(df_copy[col], errors='coerce', format='mixed')
            
            if pd.api.types.is_datetime64_any_dtype(df_copy[col]):
                df_copy[f"{col}_year"] = df_copy[col].dt.year
                df_copy[f"{col}_month"] = df_copy[col].dt.month
                df_copy[f"{col}_day"] = df_copy[col].dt.day
                df_copy[f"{col}_dayofweek"] = df_copy[col].dt.dayofweek
                df_copy[f"{col}_hour"] = df_copy[col].dt.hour if hasattr(df_copy[col].dt, 'hour') else 0
                df_copy[f"{col}_is_weekend"] = df_copy[col].dt.dayofweek.isin([5, 6]).astype(int)
                df_copy = df_copy.drop(columns=[col])
    
    cols_to_drop = ['transaction_id', 'is_fraud', 'tx_fraud', 
                    'is_fraud_reported_date', 'tx_fraud_report_date']
    for col in cols_to_drop:
        if col in df_copy.columns:
            df_copy = df_copy.drop(columns=[col])
    
    return df_copy

def align_features(df, expected_features):
    """Alinha features do DataFrame com as esperadas pelo modelo"""
    if expected_features is None:
        return df
    
    for feat in expected_features:
        if feat not in df.columns:
            df[feat] = 0
    
    df = df[expected_features]
    return df

@app.route('/api/health', methods=['GET'])
def api_health():
    """Status do sistema"""
    status = {
        'status': 'online' if stacking_model else 'offline',
        'modelo_carregado': stacking_model is not None,
        'preprocessor_carregado': preprocessor is not None,
        'features_conhecidas': len(feature_names_train) if feature_names_train else 0,
        'threshold_otimizado': BEST_CUTOFF,
        'timestamp': datetime.now().isoformat()
    }
    return jsonify(status), 200 if stacking_model else 503

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Predição individual via API
    
    Body (JSON):
    {
        "tx_datetime": "2024-01-15 14:30:00",
        "tx_amount": 250.50,
        "card_id": "CARD_001",
        "terminal_id": "TERM_101"
    }
    """
    if stacking_model is None or preprocessor is None:
        return jsonify({
            'error': 'Modelos não carregados',
            'status': 'error'
        }), 503
    
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'Nenhum dado fornecido',
                'status': 'error'
            }), 400
        
        # Validação de campos obrigatórios
        required_fields = ['tx_datetime', 'tx_amount', 'card_id', 'terminal_id']
        missing_fields = [f for f in required_fields if f not in data]
        
        if missing_fields:
            return jsonify({
                'error': f'Campos obrigatórios ausentes: {missing_fields}',
                'status': 'error'
            }), 400
        
        # Cria DataFrame
        input_df = pd.DataFrame([data])
        
        # Feature engineering
        features_engineered = apply_feature_engineering(input_df)
        
        # Alinha features
        if feature_names_train:
            features_engineered = align_features(features_engineered, feature_names_train)
        
        # Preprocessa
        features_processed = preprocessor.transform(features_engineered)
        
        # Predição
        proba = float(stacking_model.predict_proba(features_processed)[0, 1])
        prediction = int(proba >= BEST_CUTOFF)
        
        response = {
            'status': 'success',
            'prediction': {
                'is_fraud': bool(prediction),
                'fraud_probability': round(proba, 4),
                'fraud_probability_percent': f"{proba * 100:.2f}%",
                'confidence': 'high' if proba > 0.8 or proba < 0.2 else 'medium',
                'threshold_used': BEST_CUTOFF,
                'recommendation': 'BLOQUEAR TRANSAÇÃO' if prediction == 1 else 'APROVAR TRANSAÇÃO'
            },
            'input_data': {
                'tx_amount': data.get('tx_amount'),
                'tx_datetime': data.get('tx_datetime'),
                'card_id': data.get('card_id'),
                'terminal_id': data.get('terminal_id')
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error',
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/predict/batch', methods=['POST'])
def api_predict_batch():
    """
    Predição em lote via API
    
    Body (JSON):
    {
        "transactions": [
            {
                "tx_datetime": "2024-01-15 14:30:00",
                "tx_amount": 250.50,
                "card_id": "CARD_001",
                "terminal_id": "TERM_101"
            },
            ...
        ]
    }
    """
    if stacking_model is None or preprocessor is None:
        return jsonify({
            'error': 'Modelos não carregados',
            'status': 'error'
        }), 503
    
    try:
        data = request.get_json()
        
        if not data or 'transactions' not in data:
            return jsonify({
                'error': 'Formato inválido. Esperado: {"transactions": [...]}',
                'status': 'error'
            }), 400
        
        transactions = data['transactions']
        
        if not isinstance(transactions, list) or len(transactions) == 0:
            return jsonify({
                'error': 'Lista de transações vazia ou inválida',
                'status': 'error'
            }), 400
        
        # Cria DataFrame
        df_batch = pd.DataFrame(transactions)
        
        # Feature engineering
        df_engineered = apply_feature_engineering(df_batch.copy())
        
        # Alinha features
        if feature_names_train:
            df_engineered = align_features(df_engineered, feature_names_train)
        
        # Preprocessa
        X_processed = preprocessor.transform(df_engineered)
        
        # Predições
        y_proba = stacking_model.predict_proba(X_processed)[:, 1]
        y_pred = (y_proba >= BEST_CUTOFF).astype(int)
        
        # Adiciona resultados
        df_batch['fraud_probability'] = y_proba.round(4)
        df_batch['is_fraud'] = y_pred.astype(bool)
        df_batch['recommendation'] = np.where(y_pred == 1, 'BLOQUEAR', 'APROVAR')
        
        # Estatísticas
        total = len(transactions)
        frauds = int(y_pred.sum())
        legitimate = total - frauds
        
        response = {
            'status': 'success',
            'statistics': {
                'total_transactions': total,
                'frauds_detected': frauds,
                'legitimate_transactions': legitimate,
                'fraud_rate': round((frauds / total) * 100, 2),
                'threshold_used': BEST_CUTOFF
            },
            'predictions': df_batch.to_dict(orient='records'),
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error',
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/metrics', methods=['GET'])
def api_metrics():
    """Retorna métricas do modelo"""
    try:
        with open('static/plots/metrics.json', 'r') as f:
            metrics = json.load(f)
        
        return jsonify({
            'status': 'success',
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except FileNotFoundError:
        return jsonify({
            'error': 'Métricas não encontradas. Execute o notebook primeiro.',
            'status': 'error'
        }), 404
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/')
def home():
    """Dashboard principal"""
    if stacking_model is None:
        return render_template('dashboard.html', 
                             error="Modelos não carregados. Verifique os arquivos .pkl")
    
    try:
        with open('static/plots/metrics.json', 'r') as f:
            metrics = json.load(f)
        
        with open('static/plots/summary.txt', 'r', encoding='utf-8') as f:
            summary_text = f.read()
        
        return render_template('dashboard.html',
                             metrics=metrics,
                             summary_text=summary_text,
                             api_mode=True)
    
    except FileNotFoundError:
        return render_template('dashboard.html',
                             error="Gráficos não encontrados. Execute a célula de salvamento no notebook.",
                             api_mode=True)
    except Exception as e:
        return render_template('dashboard.html',
                             error=f"Erro ao carregar dashboard: {str(e)}",
                             api_mode=True)

@app.route('/docs')
def api_docs():
    """Documentação da API"""
    return render_template('api_docs.html')

if __name__ == '__main__':
    if stacking_model:
        print("🚀 API de Detecção de Fraudes iniciada!")
        print("📍 Endpoints disponíveis:")
        print("   - GET  /              → Dashboard Web")
        print("   - GET  /docs          → Documentação da API")
        print("   - GET  /api/health    → Status do sistema")
        print("   - POST /api/predict   → Predição individual")
        print("   - POST /api/predict/batch → Predição em lote")
        print("   - GET  /api/metrics   → Métricas do modelo")
        app.run(debug=True, port=5000, host='0.0.0.0')
    else:
        print("❌ Não foi possível iniciar: modelos não carregados")
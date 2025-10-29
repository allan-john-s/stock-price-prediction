from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from rest_framework.decorators import api_view
from rest_framework.response import Response
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import pickle
import os
import json

# Global variables for model and data
model = None
scaler = None
data = None
scaled_data = None
time_steps = 60

def load_model_and_data():
    """Load LSTM model and stock data"""
    global model, scaler, data, scaled_data
    
    try:
        # Load model
        model_path = 'lstm_model.h5'
        scaler_path = 'lstm_scaler.pkl'
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            model = load_model(model_path)
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
        
        # Load data
        data = pd.read_csv('dataset/stock_data.csv')
        data['Date'] = pd.to_datetime(data['Date'])
        data.dropna(inplace=True)
        data.reset_index(drop=True, inplace=True)
        
        close_prices = data['Close'].values.reshape(-1, 1)
        scaled_data = scaler.transform(close_prices)
        
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def index(request):
    """Main page view"""
    return render(request, 'predictor/index.html')

@api_view(['POST'])
def predict_price(request):
    """API endpoint for stock price prediction"""
    global model, scaler, data, scaled_data
    
    # Load model if not loaded
    if model is None:
        if not load_model_and_data():
            return Response({'error': 'Failed to load model'}, status=500)
    
    try:
        # Get date from request
        date_str = request.data.get('date')
        selected_date = pd.to_datetime(date_str)
        
        max_date = data['Date'].max()
        min_date = data['Date'].min()
        
        if selected_date <= max_date:
            # Historical prediction
            idx = (data['Date'] - selected_date).abs().argmin()
            actual_date = data['Date'].iloc[idx]
            
            if idx >= time_steps:
                start_idx = idx - time_steps
                sequence = scaled_data[start_idx:idx].reshape(1, time_steps, 1)
                
                predicted_scaled = model.predict(sequence, verbose=0)
                predicted_price = float(scaler.inverse_transform(predicted_scaled)[0][0])
                actual_price = float(data['Close'].iloc[idx])
                
                diff = abs(predicted_price - actual_price)
                accuracy = 100 - (diff / actual_price * 100)
                
                return Response({
                    'success': True,
                    'prediction_type': 'historical',
                    'selected_date': selected_date.strftime('%Y-%m-%d'),
                    'actual_date': actual_date.strftime('%Y-%m-%d'),
                    'predicted_price': round(predicted_price, 2),
                    'actual_price': round(actual_price, 2),
                    'difference': round(diff, 2),
                    'accuracy': round(accuracy, 2)
                })
            else:
                return Response({
                    'error': f'Need {time_steps} days of history before this date'
                }, status=400)
        else:
            # Future prediction
            days_ahead = (selected_date - max_date).days
            last_sequence = scaled_data[-time_steps:]
            
            current_sequence = last_sequence.copy()
            for _ in range(days_ahead):
                next_pred = model.predict(current_sequence.reshape(1, time_steps, 1), verbose=0)
                current_sequence = np.append(current_sequence[1:], next_pred[0])
                current_sequence = current_sequence.reshape(-1, 1)
            
            predicted_price = float(scaler.inverse_transform([[current_sequence[-1][0]]])[0][0])
            last_price = float(data['Close'].iloc[-1])
            change = ((predicted_price - last_price) / last_price * 100)
            
            return Response({
                'success': True,
                'prediction_type': 'future',
                'selected_date': selected_date.strftime('%Y-%m-%d'),
                'days_ahead': days_ahead,
                'predicted_price': round(predicted_price, 2),
                'last_known_price': round(last_price, 2),
                'change_percent': round(change, 2)
            })
            
    except Exception as e:
        return Response({'error': str(e)}, status=500)

@api_view(['GET'])
def get_dataset_info(request):
    """Get information about the dataset"""
    global data
    
    if data is None:
        load_model_and_data()
    
    return Response({
        'total_records': len(data),
        'date_range': {
            'start': data['Date'].min().strftime('%Y-%m-%d'),
            'end': data['Date'].max().strftime('%Y-%m-%d')
        },
        'latest_price': float(data['Close'].iloc[-1]),
        'model_type': 'LSTM (Long Short-Term Memory) Neural Network'
    })


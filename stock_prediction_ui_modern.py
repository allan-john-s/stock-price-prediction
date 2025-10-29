# --------------------------------------------
# Project: Stock Price Prediction UI (MODERN DESIGN)
# File: stock_prediction_ui_modern.py
# Author: Allan John
# Modern, attractive UI with gradient effects
# --------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime, timedelta
import os
import pickle
import calendar

class ModernStockPredictionUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📈 Stock Price Predictor - AI Powered")
        self.root.geometry("1200x900")
        # Brown gradient background
        self.root.configure(bg='#8B7355')
        
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0,1))
        self.data = None
        self.scaled_data = None
        self.time_steps = 60
        self.X_train = None
        self.y_train = None
        
        # Brown and beige color scheme
        self.colors = {
            'bg_gradient_top': '#8B7355',      # Brown
            'bg_gradient_bottom': '#6B4423',   # Dark brown
            'bg_card': '#F5E6D3',              # Light beige
            'bg_card_dark': '#E8D4B8',         # Darker beige
            'accent_brown': '#8B4513',         # Saddle brown
            'accent_tan': '#D2691E',           # Chocolate
            'accent_gold': '#DAA520',          # Goldenrod
            'accent_orange': '#CD853F',        # Peru
            'success': '#8FBC8F',              # Dark sea green
            'warning': '#DAA520',              # Goldenrod
            'danger': '#CD5C5C',               # Indian red
            'text': '#3E2723',                 # Dark brown text
            'text_light': '#5D4037',           # Medium brown
            'text_dim': '#795548'              # Light brown
        }
        
        # Create UI
        self.create_modern_ui()
        
        # Load model
        self.load_and_train()
    
    def create_modern_ui(self):
        # Main container with padding - gradient effect
        main_container = tk.Frame(self.root, bg=self.colors['bg_gradient_top'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=25, pady=25)
        
        # ===== HEADER SECTION =====
        header_frame = tk.Frame(main_container, bg='#DEB887', 
                               relief=tk.FLAT, bd=0)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Add a colorful gradient top border (brown tones)
        gradient_border = tk.Frame(header_frame, height=5)
        gradient_border.pack(fill=tk.X)
        
        # Create gradient effect with brown/beige colors
        colors_grad = ['#8B4513', '#A0522D', '#CD853F', '#DAA520', '#8B4513']
        for i, color in enumerate(colors_grad):
            tk.Frame(gradient_border, bg=color, width=240).pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        
        # Gradient effect frame
        gradient_inner = tk.Frame(header_frame, bg=self.colors['bg_card'])
        gradient_inner.pack(fill=tk.BOTH, expand=True)
        
        # Title with icon
        title_container = tk.Frame(gradient_inner, bg=self.colors['bg_card'])
        title_container.pack(pady=20)
        
        # Create gradient text effect with multiple colors
        title_frame = tk.Frame(title_container, bg=self.colors['bg_card'])
        title_frame.pack()
        
        tk.Label(title_frame, text="📈 ", font=('Helvetica', 32, 'bold'), 
                bg=self.colors['bg_card'], fg=self.colors['accent_brown']).pack(side=tk.LEFT)
        tk.Label(title_frame, text="AI Stock ", font=('Helvetica', 32, 'bold'), 
                bg=self.colors['bg_card'], fg=self.colors['accent_tan']).pack(side=tk.LEFT)
        tk.Label(title_frame, text="Predictor", font=('Helvetica', 32, 'bold'), 
                bg=self.colors['bg_card'], fg=self.colors['accent_gold']).pack(side=tk.LEFT)
        
        subtitle = tk.Label(title_container, text="Powered by Deep Learning", 
                           font=('Helvetica', 12), 
                           bg=self.colors['bg_card'], fg=self.colors['text_dim'])
        subtitle.pack()
        
        # Status indicator
        status_container = tk.Frame(gradient_inner, bg=self.colors['bg_card'])
        status_container.pack(pady=(0, 15))
        
        self.status_dot = tk.Label(status_container, text="●", 
                                   font=('Arial', 16), 
                                   bg=self.colors['bg_card'], 
                                   fg=self.colors['warning'])
        self.status_dot.pack(side=tk.LEFT, padx=5)
        
        self.status_label = tk.Label(status_container, text="Initializing...", 
                                     font=('Helvetica', 11), 
                                     bg=self.colors['bg_card'], 
                                     fg=self.colors['text'])
        self.status_label.pack(side=tk.LEFT)
        
        # ===== CONTROL PANEL =====
        # Add subtle shadow effect with layered frames
        control_shadow = tk.Frame(main_container, bg='#A0826D', relief=tk.FLAT, bd=0)
        control_shadow.pack(fill=tk.X, pady=(0, 20), padx=3)
        
        control_panel = tk.Frame(control_shadow, bg='#C9B99B', 
                                relief=tk.FLAT, bd=0)
        control_panel.pack(fill=tk.X, padx=2, pady=2)
        
        # Inner gradient effect
        control_gradient = tk.Frame(control_panel, bg=self.colors['bg_card'])
        control_gradient.pack(fill=tk.BOTH, expand=True)
        
        # Add gradient border - brown tones
        gradient_bar = tk.Frame(control_gradient, height=3)
        gradient_bar.pack(fill=tk.X)
        colors_bar = ['#8B4513', '#A0522D', '#CD853F', '#DAA520']
        for color in colors_bar:
            tk.Frame(gradient_bar, bg=color).pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        
        control_inner = tk.Frame(control_gradient, bg=self.colors['bg_card'])
        control_inner.pack(pady=25, padx=30)
        
        # Date Selection Label with gradient colors
        date_label_frame = tk.Frame(control_inner, bg=self.colors['bg_card'])
        date_label_frame.pack(pady=(0, 15))
        
        tk.Label(date_label_frame, text="🗓 ", font=('Helvetica', 14, 'bold'), 
                bg=self.colors['bg_card'], fg=self.colors['accent_orange']).pack(side=tk.LEFT)
        tk.Label(date_label_frame, text="SELECT DATE", font=('Helvetica', 12, 'bold'), 
                bg=self.colors['bg_card'], fg=self.colors['accent_brown']).pack(side=tk.LEFT)
        
        # Date pickers frame
        date_frame = tk.Frame(control_inner, bg=self.colors['bg_card'])
        date_frame.pack(pady=10)
        
        current_year = datetime.now().year
        current_month = datetime.now().month
        current_day = datetime.now().day
        
        # Style for comboboxes - Make them highly visible with gradient colors
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Modern.TCombobox',
                       fieldbackground='#FFF8DC',
                       background='#FFF8DC',
                       foreground='#3E2723',
                       arrowcolor='#8B4513',
                       borderwidth=1,
                       bordercolor='#8B4513',
                       lightcolor='#8B4513',
                       darkcolor='#A0522D',
                       relief=tk.SOLID)
        style.map('Modern.TCombobox',
                 fieldbackground=[('readonly', '#FFF8DC')],
                 selectbackground=[('readonly', '#8B4513')],
                 selectforeground=[('readonly', '#ffffff')])
        
        # Year
        year_container = tk.Frame(date_frame, bg=self.colors['bg_card'])
        year_container.pack(side=tk.LEFT, padx=10)
        tk.Label(year_container, text="Year", font=('Helvetica', 11, 'bold'), 
                bg=self.colors['bg_card'], fg=self.colors['accent_brown']).pack()
        self.year_var = tk.StringVar(value=str(current_year))
        year_combo = ttk.Combobox(year_container, textvariable=self.year_var,
                                 values=list(range(2004, current_year + 11)),
                                 width=12, font=('Helvetica', 14, 'bold'),
                                 state='readonly', style='Modern.TCombobox')
        year_combo.pack(pady=5)
        year_combo.bind('<<ComboboxSelected>>', self.update_days)
        
        # Month
        month_container = tk.Frame(date_frame, bg=self.colors['bg_card'])
        month_container.pack(side=tk.LEFT, padx=10)
        tk.Label(month_container, text="Month", font=('Helvetica', 11, 'bold'),
                bg=self.colors['bg_card'], fg=self.colors['accent_tan']).pack()
        self.month_var = tk.StringVar(value=str(current_month))
        month_names = ['1-Jan', '2-Feb', '3-Mar', '4-Apr', '5-May', '6-Jun',
                      '7-Jul', '8-Aug', '9-Sep', '10-Oct', '11-Nov', '12-Dec']
        month_combo = ttk.Combobox(month_container, textvariable=self.month_var,
                                  values=list(range(1, 13)),
                                  width=12, font=('Helvetica', 14, 'bold'),
                                  state='readonly', style='Modern.TCombobox')
        month_combo.pack(pady=5)
        month_combo.bind('<<ComboboxSelected>>', self.update_days)
        
        # Day
        day_container = tk.Frame(date_frame, bg=self.colors['bg_card'])
        day_container.pack(side=tk.LEFT, padx=10)
        tk.Label(day_container, text="Day", font=('Helvetica', 11, 'bold'),
                bg=self.colors['bg_card'], fg=self.colors['accent_gold']).pack()
        self.day_var = tk.StringVar(value=str(current_day))
        self.day_combo = ttk.Combobox(day_container, textvariable=self.day_var,
                                     values=list(range(1, 32)),
                                     width=12, font=('Helvetica', 14, 'bold'),
                                     state='readonly', style='Modern.TCombobox')
        self.day_combo.pack(pady=5)
        
        # Buttons
        button_frame = tk.Frame(control_inner, bg=self.colors['bg_card'])
        button_frame.pack(pady=20)
        
        # Predict button - black background with brown/gold text
        self.predict_btn = tk.Button(button_frame, 
                                     text="🎯 PREDICT PRICE",
                                     font=('Helvetica', 15, 'bold'),
                                     bg='#1a202c',
                                     fg='#DAA520',
                                     activebackground='#2d3748',
                                     activeforeground='#FFD700',
                                     relief=tk.RAISED,
                                     padx=40, pady=20,
                                     cursor='hand2',
                                     bd=4,
                                     command=self.predict_for_date)
        self.predict_btn.pack(side=tk.LEFT, padx=15)
        
        # Hover effect for predict button
        def on_predict_enter(e):
            self.predict_btn.config(bg='#2d3748', fg='#FFD700', relief=tk.SUNKEN)
        def on_predict_leave(e):
            self.predict_btn.config(bg='#1a202c', fg='#DAA520', relief=tk.RAISED)
        
        self.predict_btn.bind('<Enter>', on_predict_enter)
        self.predict_btn.bind('<Leave>', on_predict_leave)
        
        # Graph button - black background with orange text
        self.graph_btn = tk.Button(button_frame, 
                                   text="📊 VIEW FULL CHART",
                                   font=('Helvetica', 15, 'bold'),
                                   bg='#1a202c',
                                   fg='#CD853F',
                                   activebackground='#2d3748',
                                   activeforeground='#F4A460',
                                   relief=tk.RAISED,
                                   padx=40, pady=20,
                                   cursor='hand2',
                                   bd=4,
                                   command=self.show_full_graph)
        self.graph_btn.pack(side=tk.LEFT, padx=15)
        
        def on_graph_enter(e):
            self.graph_btn.config(bg='#2d3748', fg='#F4A460', relief=tk.SUNKEN)
        def on_graph_leave(e):
            self.graph_btn.config(bg='#1a202c', fg='#CD853F', relief=tk.RAISED)
        
        self.graph_btn.bind('<Enter>', on_graph_enter)
        self.graph_btn.bind('<Leave>', on_graph_leave)
        
        # ===== RESULTS SECTION =====
        # Add shadow layer
        results_shadow = tk.Frame(main_container, bg='#A0826D')
        results_shadow.pack(fill=tk.BOTH, expand=True, padx=3)
        
        results_frame = tk.Frame(results_shadow, bg='#C9B99B')
        results_frame.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        # Inner content with gradient
        results_inner = tk.Frame(results_frame, bg=self.colors['bg_card'])
        results_inner.pack(fill=tk.BOTH, expand=True)
        
        # Add gradient border - brown to gold
        gradient_result_bar = tk.Frame(results_inner, height=3)
        gradient_result_bar.pack(fill=tk.X)
        colors_result = ['#8B4513', '#A0522D', '#CD853F', '#DAA520']
        for color in colors_result:
            tk.Frame(gradient_result_bar, bg=color).pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        
        # Results header
        results_header = tk.Frame(results_inner, bg=self.colors['bg_card'])
        results_header.pack(fill=tk.X, pady=15, padx=20)
        
        results_label_frame = tk.Frame(results_header, bg=self.colors['bg_card'])
        results_label_frame.pack(side=tk.LEFT)
        
        tk.Label(results_label_frame, text="📋 ", font=('Helvetica', 14, 'bold'),
                bg=self.colors['bg_card'], fg=self.colors['accent_orange']).pack(side=tk.LEFT)
        tk.Label(results_label_frame, text="PREDICTION RESULTS", font=('Helvetica', 14, 'bold'),
                bg=self.colors['bg_card'], fg=self.colors['accent_brown']).pack(side=tk.LEFT)
        
        # Results display
        results_container = tk.Frame(results_inner, bg=self.colors['bg_card'])
        results_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))

        # Add subtle inner shadow to text area
        text_shadow = tk.Frame(results_container, bg='#C9A88A')
        text_shadow.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        
        text_border = tk.Frame(text_shadow, bg='#D9BC9E')
        text_border.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        self.result_text = tk.Text(text_border, 
                                   height=15, 
                                   font=('Consolas', 11),
                                   bg=self.colors['bg_card_dark'],
                                   fg=self.colors['text'],
                                   relief=tk.FLAT,
                                   padx=20, pady=20,
                                   wrap=tk.WORD,
                                   insertbackground=self.colors['accent_brown'])
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # Scrollbar
        scrollbar = tk.Scrollbar(self.result_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.result_text.yview)
    
    def update_days(self, event=None):
        """Update days based on selected month/year"""
        try:
            year = int(self.year_var.get())
            month = int(self.month_var.get())
            days_in_month = calendar.monthrange(year, month)[1]
            self.day_combo['values'] = list(range(1, days_in_month + 1))
            current_day = int(self.day_var.get())
            if current_day > days_in_month:
                self.day_var.set(str(days_in_month))
        except:
            pass
    
    def load_and_train(self):
        try:
            self.update_status("Loading dataset...", 'warning')
            
            # Load data
            self.data = pd.read_csv('dataset/stock_data.csv')
            self.data = self.data[['Date', 'Close']]
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            self.data.dropna(inplace=True)
            self.data.reset_index(drop=True, inplace=True)
            
            close_prices = self.data['Close'].values.reshape(-1, 1)
            
            model_path = 'lstm_model.h5'
            scaler_path = 'lstm_scaler.pkl'
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.update_status("Loading LSTM model...", 'warning')
                
                self.model = load_model(model_path)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                
                self.scaled_data = self.scaler.transform(close_prices)
                self.update_status("✓ Ready to predict!", 'success')
            else:
                self.update_status("Training LSTM model (this may take a minute)...", 'warning')
                
                self.scaler = MinMaxScaler(feature_range=(0,1))
                self.scaled_data = self.scaler.fit_transform(close_prices)
                
                X = []
                y = []
                for i in range(self.time_steps, len(self.scaled_data)):
                    X.append(self.scaled_data[i-self.time_steps:i, 0])
                    y.append(self.scaled_data[i, 0])
                
                self.X_train, self.y_train = np.array(X), np.array(y)
                
                # Reshape for LSTM [samples, time steps, features]
                self.X_train = np.reshape(self.X_train, (self.X_train.shape[0], self.X_train.shape[1], 1))
                
                # Build LSTM model
                self.model = Sequential([
                    LSTM(units=50, return_sequences=True, input_shape=(self.X_train.shape[1], 1)),
                    Dropout(0.2),
                    LSTM(units=50, return_sequences=True),
                    Dropout(0.2),
                    LSTM(units=50, return_sequences=False),
                    Dropout(0.2),
                    Dense(units=25),
                    Dense(units=1)
                ])
                
                self.model.compile(optimizer='adam', loss='mean_squared_error')
                
                early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
                
                self.model.fit(self.X_train, self.y_train, 
                             batch_size=32, epochs=50, 
                             callbacks=[early_stop],
                             verbose=0)
                
                self.model.save(model_path)
                with open(scaler_path, 'wb') as f:
                    pickle.dump(self.scaler, f)
                
                self.update_status("✓ Ready to predict!", 'success')
            
            X = []
            y = []
            for i in range(self.time_steps, len(self.scaled_data)):
                X.append(self.scaled_data[i-self.time_steps:i, 0])
                y.append(self.scaled_data[i, 0])
            
            self.X_train, self.y_train = np.array(X), np.array(y)
            
            self.display_welcome()
            
        except Exception as e:
            self.update_status(f"✗ Error: {str(e)}", 'danger')
            messagebox.showerror("Error", f"Failed to load model:\n{str(e)}")
    
    def update_status(self, message, status='warning'):
        """Update status indicator"""
        color_map = {
            'success': self.colors['success'],
            'warning': self.colors['warning'],
            'danger': self.colors['danger']
        }
        self.status_label.config(text=message)
        self.status_dot.config(fg=color_map.get(status, self.colors['warning']))
        self.root.update()
    
    def display_welcome(self):
        welcome_msg = f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║                     🤖 AI STOCK PRICE PREDICTOR                           ║
║                           Ready for Predictions                           ║
╚═══════════════════════════════════════════════════════════════════════════╝

📊 DATASET INFORMATION
   ├─ Total Records: {len(self.data):,}
   ├─ Date Range: {self.data['Date'].min().strftime('%Y-%m-%d')} → {self.data['Date'].max().strftime('%Y-%m-%d')}
   ├─ Training Samples: {len(self.X_train):,}
   └─ Model Type: LSTM (Long Short-Term Memory) Neural Network

💡 HOW TO USE
   1️⃣  Select a date using the dropdowns above
   2️⃣  Click "PREDICT PRICE" to get AI prediction
   3️⃣  Click "VIEW FULL CHART" to see detailed analysis

⚡ FEATURES
   ├─ Deep learning predictions with LSTM
   ├─ Historical price comparison
   ├─ Future price forecasting
   └─ Visual chart analysis

⚠️  DISCLAIMER
   Predictions are based on historical patterns. Actual market conditions
   may vary. Use this tool for educational purposes only.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(1.0, welcome_msg)
    
    def predict_for_date(self):
        if self.model is None:
            messagebox.showwarning("Please Wait", "Model is still loading...")
            return
        
        try:
            year = self.year_var.get()
            month = self.month_var.get().zfill(2)
            day = self.day_var.get().zfill(2)
            date_str = f"{year}-{month}-{day}"
            
            try:
                selected_date = pd.to_datetime(date_str)
            except:
                messagebox.showerror("Invalid Date", "Please select a valid date")
                return
            
            min_date = self.data['Date'].min()
            max_date = self.data['Date'].max()
            
            if selected_date < min_date:
                messagebox.showwarning("Date Out of Range",
                                      f"Date is before dataset start ({min_date.strftime('%Y-%m-%d')})")
                return
            
            if selected_date <= max_date:
                # Historical prediction
                idx = (self.data['Date'] - selected_date).abs().argmin()
                actual_date = self.data['Date'].iloc[idx]
                
                if idx >= self.time_steps:
                    start_idx = idx - self.time_steps
                    sequence = self.scaled_data[start_idx:idx].reshape(1, self.time_steps, 1)
                    
                    predicted_scaled = self.model.predict(sequence, verbose=0)
                    predicted_price = self.scaler.inverse_transform(predicted_scaled)[0][0]
                    actual_price = self.data['Close'].iloc[idx]
                    
                    diff = abs(predicted_price - actual_price)
                    accuracy = 100 - (diff / actual_price * 100)
                    
                    result = f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║                        🎯 PREDICTION COMPLETE                             ║
╚═══════════════════════════════════════════════════════════════════════════╝

📅 SELECTED DATE
   └─ {selected_date.strftime('%A, %B %d, %Y')}

📅 ACTUAL DATE IN DATASET
   └─ {actual_date.strftime('%A, %B %d, %Y')}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💰 PREDICTED PRICE
   └─ ₹{predicted_price:,.2f}

💰 ACTUAL PRICE
   └─ ₹{actual_price:,.2f}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 ANALYSIS
   ├─ Price Difference: ₹{diff:.2f}
   ├─ Accuracy: {accuracy:.2f}%
   └─ Status: {'✅ Excellent Prediction!' if accuracy > 98 else '✓ Good Prediction' if accuracy > 95 else '⚠️ Moderate Variance'}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    """
                    self.result_text.delete(1.0, tk.END)
                    self.result_text.insert(1.0, result)
                    self.update_status(f"✓ Predicted: ₹{predicted_price:,.2f}", 'success')
                else:
                    messagebox.showinfo("Insufficient Data",
                                      f"Need {self.time_steps} days of history before this date")
            else:
                # Future prediction
                days_ahead = (selected_date - max_date).days
                last_sequence = self.scaled_data[-self.time_steps:]
                
                current_sequence = last_sequence.copy()
                for _ in range(days_ahead):
                    next_pred = self.model.predict(current_sequence.reshape(1, self.time_steps, 1), verbose=0)
                    current_sequence = np.append(current_sequence[1:], next_pred[0])
                    current_sequence = current_sequence.reshape(-1, 1)
                
                predicted_price = self.scaler.inverse_transform([[current_sequence[-1][0]]])[0][0]
                last_price = self.data['Close'].iloc[-1]
                change = ((predicted_price - last_price) / last_price * 100)
                
                result = f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║                     🔮 FUTURE PRICE FORECAST                              ║
╚═══════════════════════════════════════════════════════════════════════════╝

📅 FORECAST DATE
   └─ {selected_date.strftime('%A, %B %d, %Y')}

📅 DAYS INTO FUTURE
   └─ {days_ahead} days from last known data

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💰 PREDICTED PRICE
   └─ ₹{predicted_price:,.2f}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 COMPARISON WITH LAST KNOWN PRICE
   ├─ Last Known Price: ₹{last_price:,.2f} ({max_date.strftime('%Y-%m-%d')})
   ├─ Predicted Change: {change:+.2f}%
   └─ Trend: {'📈 Upward' if change > 0 else '📉 Downward' if change < 0 else '➡️ Stable'}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚠️  FUTURE PREDICTION NOTICE
   This forecast is based on historical patterns and AI modeling.
   Actual market conditions, news, and events may cause significant
   variations. Use this prediction for reference only.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                """
                self.result_text.delete(1.0, tk.END)
                self.result_text.insert(1.0, result)
                self.update_status(f"✓ Forecast: ₹{predicted_price:,.2f} ({change:+.1f}%)", 'success')
                
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error:\n{str(e)}")
            self.update_status(f"✗ Prediction failed", 'danger')
    
    def show_full_graph(self):
        if self.model is None or self.X_train is None:
            messagebox.showwarning("Please Wait", "Model is still loading...")
            return
        
        try:
            # Predict on training data
            predictions = self.model.predict(self.X_train, verbose=0)
            predictions_prices = self.scaler.inverse_transform(predictions)
            actual_prices = self.scaler.inverse_transform(self.y_train.reshape(-1, 1))
            
            # Calculate metrics
            mae = np.mean(np.abs(predictions_prices - actual_prices))
            rmse = np.sqrt(np.mean((predictions_prices - actual_prices)**2))
            accuracy = 100 - (mae / np.mean(actual_prices) * 100)
            
            # Create modern plot with brown/beige colors
            plt.style.use('default')
            fig, ax = plt.subplots(figsize=(14, 8), facecolor=self.colors['bg_card'])
            ax.set_facecolor(self.colors['bg_card_dark'])
            
            # Plot data with brown/gold colors
            ax.plot(actual_prices, color='#8B4513', linewidth=2.5, 
                   label='Actual Price', alpha=0.9)
            ax.plot(predictions_prices, color='#DAA520', linewidth=2.5, 
                   label='Predicted Price', alpha=0.8, linestyle='--')
            
            # Styling
            ax.set_title('📈 Stock Price Prediction Analysis', 
                        fontsize=20, fontweight='bold', color='#8B4513', pad=20)
            ax.set_xlabel('Time Period (Days)', fontsize=13, color='#3E2723')
            ax.set_ylabel('Stock Price (₹)', fontsize=13, color='#3E2723')
            ax.legend(fontsize=12, loc='upper left', framealpha=0.95, facecolor='white', edgecolor='#8B4513')
            ax.grid(True, alpha=0.3, linestyle='--', color='#A0826D')
            
            # Metrics box with brown border
            metrics_text = f'Model Performance\n' \
                          f'────────────────\n' \
                          f'MAE: ₹{mae:.2f}\n' \
                          f'RMSE: ₹{rmse:.2f}\n' \
                          f'Accuracy: {accuracy:.2f}%\n' \
                          f'────────────────\n' \
                          f'Final Actual: ₹{actual_prices[-1][0]:.2f}\n' \
                          f'Final Predicted: ₹{predictions_prices[-1][0]:.2f}'
            
            ax.text(0.98, 0.02, metrics_text,
                   transform=ax.transAxes,
                   fontsize=11,
                   verticalalignment='bottom',
                   horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='#FFF8DC', alpha=0.95, edgecolor='#8B4513', linewidth=2.5),
                   color='#3E2723',
                   family='monospace')
            
            plt.tight_layout()
            
            # Display in new window
            chart_window = tk.Toplevel(self.root)
            chart_window.title("📊 Full Prediction Chart")
            chart_window.configure(bg=self.colors['bg_card'])
            
            canvas = FigureCanvasTkAgg(fig, master=chart_window)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
        except Exception as e:
            messagebox.showerror("Chart Error", f"Error creating chart:\n{str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = ModernStockPredictionUI(root)
    root.mainloop()

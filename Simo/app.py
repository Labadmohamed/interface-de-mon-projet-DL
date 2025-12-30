import streamlit as st
import pandas as pd
import numpy as np
import joblib
from keras.models import load_model
import plotly.graph_objects as go

# Set page config with light theme
st.set_page_config(
    page_title="Stock Price Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for deep blue theme
st.markdown("""
    <style>
    .main {
        background-color: #0A1929;
    }
    .stApp {
        background-color: #0A1929;
    }
    .stButton>button {
        background-color: #5BA3F5;
        color: white;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #7BB3FF;
    }
    h1 {
        color: #E8F4F8;
    }
    h2, h3 {
        color: #5BA3F5;
    }
    p, div {
        color: #E8F4F8;
    }
    .stDataFrame {
        background-color: #132F4C;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("📈 Stock Price Prediction Dashboard")
st.write("Upload a CSV file containing Date, Open, High, Low, Close, Adj Close, Volume")

# ===============================
# Load Models and Scaler
# ===============================
@st.cache_resource
def load_all_models():
    lr = joblib.load("linear_regression_model.pkl")
    mlp = load_model("mlp_model.keras")
    cnn = load_model("cnn_model.keras")
    scaler = joblib.load("scaler.pkl")
    return lr, mlp, cnn, scaler

lr_model, mlp_model, cnn_model, scaler = load_all_models()

# ===============================
# File upload
# ===============================
file = st.file_uploader("Upload your CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    # 🔥 IMPORTANT: Clean column names
    df.columns = df.columns.str.strip()

    st.write("### 📄 Uploaded Data")
    st.dataframe(df.head())

    required_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    
    # Clean column names
    df.columns = df.columns.str.strip()  # clean spaces
    df.columns = df.columns.str.replace('\ufeff', '')  # remove BOM
    df.columns = df.columns.str.replace(r'\s+', ' ', regex=True)  # normalize weird spaces


    if not all(col in df.columns for col in required_cols):
        missing = [c for c in required_cols if c not in df.columns]
        st.error(f"❌ Missing columns: {missing}")
        st.error("CSV file must contain: Date, Open, High, Low, Close, Adj Close, Volume")
        st.stop()

    # Store actual close for comparison
    y_actual = df["Close"].values

    st.write("### 🤖 Running Predictions...")

    # ---------- Calculate Technical Indicators for Linear Regression ----------
    # The Linear Regression model was trained with: ['Open', 'High', 'Low', 'Volume', 'EMA_5', 'EMA_15', 'MACD']
    # Calculate these technical indicators from the Close prices
    df['EMA_5'] = df['Close'].ewm(span=5, adjust=False).mean().shift()
    df['EMA_15'] = df['Close'].ewm(span=15, adjust=False).mean().shift()
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA_12'] - df['EMA_26']

    # ---------- Linear Regression INPUT ----------
    # Try to align columns with what the LR model saw during training
    try:
        # Try to use the features the model expects
        if hasattr(lr_model, "feature_names_in_"):
            # Model has feature names, use them
            available_features = lr_model.feature_names_in_
            # Check which features are available in our data (including calculated ones)
            missing_features = [f for f in available_features if f not in df.columns]
            if missing_features:
                st.warning(f"⚠️ Linear Regression model expects features: {list(available_features)}")
                st.warning(f"⚠️ Missing features: {missing_features}")
                st.warning("⚠️ Using available features only. Predictions may be inaccurate.")
                # Use only available features
                available_in_data = [f for f in available_features if f in df.columns]
                if len(available_in_data) == 0:
                    st.error("❌ No matching features found for Linear Regression model.")
                    st.stop()
                X_lr = df[available_in_data]
            else:
                X_lr = df[available_features]
        else:
            # Model doesn't have feature names, use the expected features from training
            expected_features = ['Open', 'High', 'Low', 'Volume', 'EMA_5', 'EMA_15', 'MACD']
            available_features = [f for f in expected_features if f in df.columns]
            if len(available_features) < len(expected_features):
                missing = [f for f in expected_features if f not in available_features]
                st.warning(f"⚠️ Missing features: {missing}")
            if len(available_features) < 3:
                st.error("❌ Not enough features available for Linear Regression.")
                st.stop()
            X_lr = df[available_features]
        
        # Drop rows with NaN values (from EMA calculations)
        X_lr_clean = X_lr.dropna()
        if len(X_lr_clean) == 0:
            st.error("❌ No valid data after calculating technical indicators. Need more data points.")
            st.stop()
        
        # Align y_actual with cleaned X_lr
        y_actual_aligned = df.loc[X_lr_clean.index, "Close"].values
        X_lr = X_lr_clean
        
    except Exception as e:
        st.error(f"❌ Error preparing Linear Regression features: {str(e)}")
        st.stop()

    # LR prediction
    try:
        y_pred_lr = lr_model.predict(X_lr)
        y_pred_lr_actual = y_pred_lr.flatten()
        
        # Create full-length prediction array aligned with original data
        y_pred_lr_full = np.full(len(y_actual), np.nan)
        y_pred_lr_full[X_lr.index] = y_pred_lr_actual
        y_pred_lr_actual = y_pred_lr_full
    except Exception as e:
        st.error(f"❌ Error in Linear Regression prediction: {str(e)}")
        y_pred_lr_actual = None

    # ---------- Deep Learning INPUT (MLP/CNN) ----------
    # These models expect sequences of 60 timesteps (Close prices)
    seq_length = 60
    
    # Prepare Close prices for sequence creation
    close_prices = df["Close"].values.astype("float32")
    
    # Check if we have enough data for sequences
    if len(close_prices) < seq_length:
        st.warning(f"⚠️ Need at least {seq_length} data points for MLP/CNN predictions. You have {len(close_prices)}.")
        st.warning("⚠️ Skipping MLP/CNN predictions.")
        y_pred_mlp_actual = None
        y_pred_cnn_actual = None
    else:
        # Scale the Close prices using the scaler
        close_scaled = scaler.transform(close_prices.reshape(-1, 1)).flatten()
        
        # Create sequences
        X_dl_sequences = []
        y_dl_indices = []
        
        for i in range(seq_length, len(close_scaled)):
            X_dl_sequences.append(close_scaled[i-seq_length:i])
            y_dl_indices.append(i)
        
        if len(X_dl_sequences) == 0:
            st.warning("⚠️ Could not create sequences for MLP/CNN predictions.")
            y_pred_mlp_actual = None
            y_pred_cnn_actual = None
        else:
            X_dl = np.array(X_dl_sequences).reshape((len(X_dl_sequences), seq_length, 1))
            
            # MLP prediction
            try:
                y_pred_mlp_scaled = mlp_model.predict(X_dl, verbose=0)
                y_pred_mlp_actual = scaler.inverse_transform(y_pred_mlp_scaled).flatten()
            except Exception as e:
                st.warning(f"⚠️ Error in MLP prediction: {str(e)}")
                y_pred_mlp_actual = None
            
            # CNN prediction
            try:
                y_pred_cnn_scaled = cnn_model.predict(X_dl, verbose=0)
                y_pred_cnn_actual = scaler.inverse_transform(y_pred_cnn_scaled).flatten()
            except Exception as e:
                st.warning(f"⚠️ Error in CNN prediction: {str(e)}")
                y_pred_cnn_actual = None

    # ===============================
    # Create output DataFrame
    # ===============================
    results_data = {
        "Date": df["Date"].values,
        "Actual Close": y_actual,
    }
    
    if y_pred_lr_actual is not None:
        # y_pred_lr_actual is already aligned with y_actual (NaN for rows without predictions)
        results_data["LR Prediction"] = y_pred_lr_actual
    
    if y_pred_mlp_actual is not None:
        # MLP/CNN predictions start from index seq_length
        padded_mlp = np.full(len(y_actual), np.nan)
        start_idx = seq_length
        padded_mlp[start_idx:start_idx+len(y_pred_mlp_actual)] = y_pred_mlp_actual
        results_data["MLP Prediction"] = padded_mlp
    
    if y_pred_cnn_actual is not None:
        padded_cnn = np.full(len(y_actual), np.nan)
        start_idx = seq_length
        padded_cnn[start_idx:start_idx+len(y_pred_cnn_actual)] = y_pred_cnn_actual
        results_data["CNN Prediction"] = padded_cnn
    
    results = pd.DataFrame(results_data)

    st.write("### 📊 Prediction Results")
    st.dataframe(results)

    # ===============================
    # Plot results
    # ===============================
    st.write("### 📈 Predictions vs Actual")

    fig = go.Figure()
    
    # Bright colors for deep blue background
    colors = {
        'actual': '#FFFFFF',      # White for actual (high contrast)
        'lr': '#5BA3F5',          # Bright blue for LR
        'mlp': '#E6e75a',         # Lighter blue for MLP
        'cnn': '#1b8e68'          # Lightest blue for CNN
    }
    
    fig.add_trace(go.Scatter(
        x=results["Date"], 
        y=results["Actual Close"], 
        mode='lines', 
        name='Actual Close', 
        line=dict(color=colors['actual'], width=2.5)
    ))
    
    if y_pred_lr_actual is not None and "LR Prediction" in results.columns:
        fig.add_trace(go.Scatter(
            x=results["Date"], 
            y=results["LR Prediction"], 
            mode='lines', 
            name='LR Prediction', 
            line=dict(color=colors['lr'], width=2, dash='solid')
        ))
    
    if y_pred_mlp_actual is not None and "MLP Prediction" in results.columns:
        fig.add_trace(go.Scatter(
            x=results["Date"], 
            y=results["MLP Prediction"], 
            mode='lines', 
            name='MLP Prediction', 
            line=dict(color=colors['mlp'], width=2, dash='solid')
        ))
    
    if y_pred_cnn_actual is not None and "CNN Prediction" in results.columns:
        fig.add_trace(go.Scatter(
            x=results["Date"], 
            y=results["CNN Prediction"], 
            mode='lines', 
            name='CNN Prediction', 
            line=dict(color=colors['cnn'], width=2, dash='solid')
        ))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Close Price",
        legend_title="Model",
        hovermode='x unified',
        plot_bgcolor='#132F4C',
        paper_bgcolor='#0A1929',
        font=dict(color='#E8F4F8', family='sans serif'),
        xaxis=dict(
            gridcolor='#1E3A5F',
            linecolor='#5BA3F5',
            zerolinecolor='#1E3A5F'
        ),
        yaxis=dict(
            gridcolor='#1E3A5F',
            linecolor='#5BA3F5',
            zerolinecolor='#1E3A5F'
        ),
        legend=dict(
            bgcolor='#132F4C',
            bordercolor='#5BA3F5',
            borderwidth=1,
            font=dict(color='#E8F4F8')
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    # ===============================
    # Download results
    # ===============================
    st.write("### 💾 Download Predictions")

    csv_result = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV Results",
        data=csv_result,
        file_name="predictions.csv",
        mime="text/csv"
    )

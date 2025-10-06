"""
Streamlit Web Application for Hybrid Stock Forecasting Framework
Main application with live API integration and interactive dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import logging
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Import custom modules
from utils.api_data import LiveDataCollector
from utils.preprocessing import StreamlitDataProcessor
from utils.predictor import StreamlitPredictor
from utils.visualizer import StreamlitVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Hybrid Stock Forecasting Framework",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .prediction-card {
        background-color: #e8f5e8;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 2px solid #28a745;
        text-align: center;
        margin: 1rem 0;
    }
    .error-card {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 2px solid #dc3545;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitApp:
    """Main Streamlit application class"""
    
    def __init__(self):
        self.data_collector = LiveDataCollector()
        self.data_processor = StreamlitDataProcessor()
        self.predictor = StreamlitPredictor()
        self.visualizer = StreamlitVisualizer()
        
        # Create output directories
        self.output_dir = "sample_run_output"
        os.makedirs(f"{self.output_dir}/datafiles", exist_ok=True)
        os.makedirs(f"{self.output_dir}/processed", exist_ok=True)
        os.makedirs(f"{self.output_dir}/predictions", exist_ok=True)
        os.makedirs(f"{self.output_dir}/logs", exist_ok=True)
    
    def run(self):
        """Run the main Streamlit application"""
        # Header
        st.markdown('<h1 class="main-header">📈 Hybrid Stock Forecasting Framework</h1>', unsafe_allow_html=True)
        st.markdown("---")
        
        # Sidebar controls
        self.render_sidebar()
        
        # Main content
        if st.session_state.get('data_loaded', False):
            self.render_main_dashboard()
        else:
            self.render_welcome_page()
    
    def render_sidebar(self):
        """Render sidebar controls"""
        st.sidebar.title("🎛️ Control Panel")
        st.sidebar.markdown("---")
        
        # Stock symbol selection
        st.sidebar.subheader("📊 Stock Selection")
        symbol_options = {
            "NIFTY 50": "NIFTY 50",
            "RELIANCE": "RELIANCE.NS",
            "TCS": "TCS.NS", 
            "HDFC": "HDFC.NS",
            "INFY": "INFY.NS",
            "ICICIBANK": "ICICIBANK.NS",
            "AAPL": "AAPL",
            "GOOGL": "GOOGL",
            "MSFT": "MSFT"
        }
        
        selected_symbol = st.sidebar.selectbox(
            "Select Stock Symbol",
            options=list(symbol_options.keys()),
            index=0
        )
        st.session_state['symbol'] = symbol_options[selected_symbol]
        
        # Date range selection
        st.sidebar.subheader("📅 Date Range")
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            start_date = st.date_input(
                "Start Date",
                value=datetime.now() - timedelta(days=365),
                max_value=datetime.now()
            )
        
        with col2:
            end_date = st.date_input(
                "End Date",
                value=datetime.now(),
                max_value=datetime.now()
            )
        
        st.session_state['start_date'] = start_date.strftime('%Y-%m-%d')
        st.session_state['end_date'] = end_date.strftime('%Y-%m-%d')
        
        # Data sources
        st.sidebar.subheader("🔗 Data Sources")
        include_nse = st.sidebar.checkbox("NSE Data", value=True)
        include_yfinance = st.sidebar.checkbox("Yahoo Finance", value=True)
        include_twitter = st.sidebar.checkbox("Twitter Sentiment", value=True)
        
        st.session_state['data_sources'] = {
            'nse': include_nse,
            'yfinance': include_yfinance,
            'twitter': include_twitter
        }
        
        # Model selection
        st.sidebar.subheader("🤖 Model Selection")
        model_options = {
            "LSTM Only": "lstm",
            "LSTM + Sentiment": "lstm_sentiment", 
            "LSTM + Volatility": "lstm_volatility",
            "Hybrid Ensemble": "ensemble"
        }
        
        selected_model = st.sidebar.selectbox(
            "Choose Model",
            options=list(model_options.keys()),
            index=3
        )
        st.session_state['model_type'] = model_options[selected_model]
        
        # Action buttons
        st.sidebar.markdown("---")
        
        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button("🔄 Load Data", type="primary"):
                self.load_data()
        
        with col2:
            if st.button("🔮 Predict", type="secondary"):
                self.make_prediction()
        
        # Display current status
        if st.session_state.get('data_loaded', False):
            st.sidebar.success("✅ Data Loaded")
        if st.session_state.get('prediction_made', False):
            st.sidebar.success("✅ Prediction Made")
    
    def render_welcome_page(self):
        """Render welcome page when no data is loaded"""
        st.markdown("""
        ## Welcome to the Hybrid Stock Forecasting Framework! 🚀
        
        This application provides real-time stock market analysis and prediction using advanced deep learning models.
        
        ### Features:
        - **Live Data Collection**: NSE, Yahoo Finance, and Twitter sentiment data
        - **Advanced Models**: LSTM, CNN+LSTM, Transformer, and Ensemble models
        - **Interactive Visualizations**: Real-time charts and metrics
        - **Multiple Data Sources**: Comprehensive market analysis
        
        ### Getting Started:
        1. Select a stock symbol from the sidebar
        2. Choose your date range
        3. Select data sources (NSE, Yahoo Finance, Twitter)
        4. Choose your preferred model
        5. Click "Load Data" to fetch and process data
        6. Click "Predict" to get next-day price predictions
        
        ### Model Types:
        - **LSTM Only**: Basic LSTM neural network
        - **LSTM + Sentiment**: LSTM with Twitter sentiment features
        - **LSTM + Volatility**: LSTM with volatility modeling
        - **Hybrid Ensemble**: Combination of all models for best accuracy
        """)
        
        # Display sample data if available
        if os.path.exists("comparison_dashboard/demo_data.csv"):
            st.markdown("### 📊 Sample Data Preview")
            sample_data = pd.read_csv("comparison_dashboard/demo_data.csv")
            st.dataframe(sample_data.head(10))
    
    def render_main_dashboard(self):
        """Render main dashboard when data is loaded"""
        if 'processed_data' not in st.session_state:
            st.error("No processed data available. Please load data first.")
            return
        
        data = st.session_state['processed_data']
        
        # Dataset summary
        st.subheader("📊 Dataset Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", len(data))
        with col2:
            st.metric("Features", data.shape[1])
        with col3:
            st.metric("Date Range", f"{data['Date'].min()} to {data['Date'].max()}")
        with col4:
            missing_pct = (data.isnull().sum().sum() / (data.shape[0] * data.shape[1])) * 100
            st.metric("Missing Data", f"{missing_pct:.1f}%")
        
        # Charts section
        st.markdown("---")
        st.subheader("📈 Market Analysis")
        
        # Price chart
        price_chart = self.visualizer.create_price_chart(data, "Stock Price Analysis")
        st.plotly_chart(price_chart, use_container_width=True)
        
        # Additional charts in tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Volume", "😊 Sentiment", "📉 Volatility", "🔮 Predictions"])
        
        with tab1:
            volume_chart = self.visualizer.create_volume_chart(data, "Trading Volume")
            st.plotly_chart(volume_chart, use_container_width=True)
        
        with tab2:
            if 'Sentiment_Score' in data.columns:
                sentiment_chart = self.visualizer.create_sentiment_chart(data, "Sentiment Analysis")
                st.plotly_chart(sentiment_chart, use_container_width=True)
            else:
                st.info("Sentiment data not available. Enable Twitter sentiment in data sources.")
        
        with tab3:
            if 'Volatility' in data.columns:
                volatility_chart = self.visualizer.create_volatility_chart(data, "Volatility Analysis")
                st.plotly_chart(volatility_chart, use_container_width=True)
            else:
                st.info("Volatility data not available.")
        
        with tab4:
            self.render_prediction_section()
    
    def render_prediction_section(self):
        """Render prediction section"""
        if 'prediction_result' not in st.session_state:
            st.info("Click 'Predict' button to generate predictions.")
            return
        
        result = st.session_state['prediction_result']
        
        # Prediction display
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.markdown(f"### 🔮 Next-Day Price Prediction")
        st.markdown(f"**Predicted Price:** ${result.get('prediction', 0.0):.2f}")
        st.markdown(f"**Model:** {result.get('model_type', 'Unknown').upper()}")
        st.markdown(f"**Confidence:** {result.get('confidence', 0.0):.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Model metrics
        if 'metrics' in result:
            st.subheader("📊 Model Performance")
            metrics_chart = self.visualizer.create_metrics_dashboard(result['metrics'])
            st.plotly_chart(metrics_chart, use_container_width=True)
        
        # Model comparison if ensemble
        if result.get('model_type') == 'ensemble' and 'individual_predictions' in result:
            st.subheader("🔄 Model Comparison")
            comparison_chart = self.visualizer.create_model_comparison_chart(result['individual_predictions'])
            st.plotly_chart(comparison_chart, use_container_width=True)
    
    def load_data(self):
        """Load and process data"""
        try:
            with st.spinner("🔄 Loading data from APIs..."):
                # Collect data
                data_sources = st.session_state['data_sources']
                symbol = st.session_state['symbol']
                start_date = st.session_state['start_date']
                end_date = st.session_state['end_date']
                
                # Collect data from APIs
                raw_data = self.data_collector.collect_all_data(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    include_nse=data_sources['nse'],
                    include_yfinance=data_sources['yfinance'],
                    include_twitter=data_sources['twitter']
                )
                
                if not raw_data:
                    st.error("No data collected. Please check your data source selections.")
                    return
                
                # Save raw data
                for source, df in raw_data.items():
                    df.to_csv(f"{self.output_dir}/datafiles/{source}_data.csv", index=False)
                
                # Process data
                with st.spinner("🔧 Processing and engineering features..."):
                    # Merge datasets
                    merged_data = self.data_processor.merge_datasets(raw_data)
                    
                    # Clean and standardize
                    cleaned_data = self.data_processor.clean_and_standardize(merged_data)
                    
                    # Create advanced features
                    include_sentiment = data_sources['twitter']
                    featured_data = self.data_processor.create_advanced_features(
                        cleaned_data, 
                        include_sentiment=include_sentiment
                    )
                    
                    # Process sentiment if available
                    if data_sources['twitter'] and 'twitter' in raw_data:
                        featured_data = self.data_processor.process_sentiment_data(
                            featured_data, 
                            raw_data['twitter']
                        )
                    
                    # Save processed data
                    featured_data.to_csv(f"{self.output_dir}/processed/processed_data.csv", index=False)
                    
                    # Store in session state
                    st.session_state['processed_data'] = featured_data
                    st.session_state['data_loaded'] = True
                
                st.success(f"✅ Data loaded successfully! {len(featured_data)} records, {featured_data.shape[1]} features")
                
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")
            logger.error(f"Data loading error: {e}")
    
    def make_prediction(self):
        """Make prediction using selected model"""
        try:
            if 'processed_data' not in st.session_state:
                st.error("Please load data first.")
                return
            
            with st.spinner("🔮 Generating prediction..."):
                data = st.session_state['processed_data']
                model_type = st.session_state['model_type']
                
                # Prepare data for ML
                X, y, feature_names = self.data_processor.prepare_for_ml(data)
                
                if len(X) == 0:
                    st.error("Insufficient data for prediction. Need at least 30 days of data.")
                    return
                
                # Get latest sequence for prediction
                latest_sequence = X[-1:]  # Last sequence
                
                # Get the scaler for inverse transformation
                scaler_y = getattr(self.data_processor, 'scaler_y', None)
                
                # Make prediction based on model type
                if model_type == 'ensemble':
                    result = self.predictor.get_ensemble_prediction(latest_sequence[0], scaler_y)
                else:
                    result = self.predictor.predict_next_day(model_type, latest_sequence[0], scaler_y)
                
                # Store result
                st.session_state['prediction_result'] = result
                st.session_state['prediction_made'] = True
                
                # Save prediction
                prediction_data = {
                    'timestamp': datetime.now().isoformat(),
                    'symbol': st.session_state['symbol'],
                    'model_type': model_type,
                    'prediction': result['prediction'],
                    'confidence': result['confidence'],
                    'metrics': result.get('metrics', {})
                }
                
                with open(f"{self.output_dir}/predictions/latest_prediction.json", 'w') as f:
                    json.dump(prediction_data, f, indent=2)
                
                st.success(f"✅ Prediction generated: ${result['prediction']:.2f}")
                
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")
            logger.error(f"Prediction error: {e}")

def main():
    """Main function to run the Streamlit app"""
    app = StreamlitApp()
    app.run()

if __name__ == "__main__":
    main()

"""
Visualization Module for Streamlit App
Creates interactive charts and metrics dashboards using Plotly
"""

import os
import sys
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StreamlitVisualizer:
    """Streamlit-specific visualizer for interactive charts and dashboards"""
    
    def __init__(self):
        self.color_palette = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff7f0e',
            'info': '#17a2b8',
            'light': '#f8f9fa',
            'dark': '#343a40'
        }
    
    def create_price_chart(self, df: pd.DataFrame, title: str = "Stock Price Analysis") -> go.Figure:
        """Create interactive price chart with candlesticks"""
        try:
            fig = go.Figure()
            
            if 'Date' in df.columns and 'Close' in df.columns:
                # Convert Date to datetime if needed
                df['Date'] = pd.to_datetime(df['Date'])
                
                # Add candlestick chart if OHLC data available
                if all(col in df.columns for col in ['Open', 'High', 'Low', 'Close']):
                    fig.add_trace(go.Candlestick(
                        x=df['Date'],
                        open=df['Open'],
                        high=df['High'],
                        low=df['Low'],
                        close=df['Close'],
                        name="Price",
                        increasing_line_color=self.color_palette['success'],
                        decreasing_line_color=self.color_palette['danger']
                    ))
                else:
                    # Simple line chart
                    fig.add_trace(go.Scatter(
                        x=df['Date'],
                        y=df['Close'],
                        mode='lines',
                        name='Close Price',
                        line=dict(color=self.color_palette['primary'], width=2)
                    ))
                
                # Add moving averages if available
                if 'SMA_20' in df.columns:
                    fig.add_trace(go.Scatter(
                        x=df['Date'],
                        y=df['SMA_20'],
                        mode='lines',
                        name='SMA 20',
                        line=dict(color=self.color_palette['secondary'], width=1, dash='dash')
                    ))
                
                if 'SMA_50' in df.columns:
                    fig.add_trace(go.Scatter(
                        x=df['Date'],
                        y=df['SMA_50'],
                        mode='lines',
                        name='SMA 50',
                        line=dict(color=self.color_palette['warning'], width=1, dash='dash')
                    ))
            
            # Update layout
            fig.update_layout(
                title=title,
                xaxis_title="Date",
                yaxis_title="Price",
                template="plotly_white",
                hovermode='x unified',
                showlegend=True,
                height=500
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating price chart: {e}")
            return self._create_error_chart("Error creating price chart")
    
    def create_volume_chart(self, df: pd.DataFrame, title: str = "Trading Volume") -> go.Figure:
        """Create volume chart"""
        try:
            if 'Date' not in df.columns or 'Volume' not in df.columns:
                return self._create_error_chart("Volume data not available")
            
            df['Date'] = pd.to_datetime(df['Date'])
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df['Date'],
                y=df['Volume'],
                name='Volume',
                marker_color=self.color_palette['info']
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title="Date",
                yaxis_title="Volume",
                template="plotly_white",
                height=300
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating volume chart: {e}")
            return self._create_error_chart("Error creating volume chart")
    
    def create_sentiment_chart(self, df: pd.DataFrame, title: str = "Sentiment Analysis") -> go.Figure:
        """Create sentiment analysis chart"""
        try:
            if 'Date' not in df.columns or 'Sentiment_Score' not in df.columns:
                return self._create_error_chart("Sentiment data not available")
            
            df['Date'] = pd.to_datetime(df['Date'])
            
            fig = go.Figure()
            
            # Add sentiment score line
            fig.add_trace(go.Scatter(
                x=df['Date'],
                y=df['Sentiment_Score'],
                mode='lines+markers',
                name='Sentiment Score',
                line=dict(color=self.color_palette['primary'], width=2),
                marker=dict(size=4)
            ))
            
            # Add zero line
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            
            # Add sentiment count if available
            if 'Sentiment_Count' in df.columns:
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(
                    x=df['Date'],
                    y=df['Sentiment_Count'],
                    name='Tweet Count',
                    marker_color=self.color_palette['secondary'],
                    opacity=0.6
                ))
                
                # Create subplot with secondary y-axis
                from plotly.subplots import make_subplots
                fig = make_subplots(
                    rows=2, cols=1,
                    subplot_titles=('Sentiment Score', 'Tweet Count'),
                    vertical_spacing=0.1
                )
                
                fig.add_trace(go.Scatter(
                    x=df['Date'],
                    y=df['Sentiment_Score'],
                    mode='lines+markers',
                    name='Sentiment Score',
                    line=dict(color=self.color_palette['primary'], width=2)
                ), row=1, col=1)
                
                fig.add_trace(go.Bar(
                    x=df['Date'],
                    y=df['Sentiment_Count'],
                    name='Tweet Count',
                    marker_color=self.color_palette['secondary'],
                    opacity=0.6
                ), row=2, col=1)
            
            fig.update_layout(
                title=title,
                template="plotly_white",
                height=400,
                showlegend=True
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating sentiment chart: {e}")
            return self._create_error_chart("Error creating sentiment chart")
    
    def create_volatility_chart(self, df: pd.DataFrame, title: str = "Volatility Analysis") -> go.Figure:
        """Create volatility analysis chart"""
        try:
            if 'Date' not in df.columns or 'Volatility' not in df.columns:
                return self._create_error_chart("Volatility data not available")
            
            df['Date'] = pd.to_datetime(df['Date'])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['Date'],
                y=df['Volatility'],
                mode='lines',
                name='Volatility',
                line=dict(color=self.color_palette['danger'], width=2),
                fill='tonexty'
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title="Date",
                yaxis_title="Volatility",
                template="plotly_white",
                height=300
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating volatility chart: {e}")
            return self._create_error_chart("Error creating volatility chart")
    
    def create_prediction_chart(self, actual: List[float], predicted: List[float], 
                               dates: List[str] = None, title: str = "Prediction vs Actual") -> go.Figure:
        """Create prediction comparison chart"""
        try:
            fig = go.Figure()
            
            x_axis = dates if dates else list(range(len(actual)))
            
            # Add actual values
            fig.add_trace(go.Scatter(
                x=x_axis,
                y=actual,
                mode='lines+markers',
                name='Actual',
                line=dict(color=self.color_palette['primary'], width=2),
                marker=dict(size=4)
            ))
            
            # Add predicted values
            fig.add_trace(go.Scatter(
                x=x_axis,
                y=predicted,
                mode='lines+markers',
                name='Predicted',
                line=dict(color=self.color_palette['secondary'], width=2),
                marker=dict(size=4)
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title="Time",
                yaxis_title="Price",
                template="plotly_white",
                hovermode='x unified',
                showlegend=True,
                height=400
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating prediction chart: {e}")
            return self._create_error_chart("Error creating prediction chart")
    
    def create_metrics_dashboard(self, metrics: Dict[str, float], title: str = "Model Performance Metrics") -> go.Figure:
        """Create metrics dashboard with gauge charts"""
        try:
            # Create subplots for different metrics
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=('RMSE', 'MAE', 'R² Score', 'MAPE (%)', 'Directional Accuracy (%)', 'Confidence (%)'),
                specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
                       [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]]
            )
            
            # RMSE
            fig.add_trace(go.Indicator(
                mode="gauge+number",
                value=metrics.get('rmse', 0),
                title={'text': "RMSE"},
                gauge={'axis': {'range': [None, 5]},
                       'bar': {'color': self.color_palette['danger']},
                       'steps': [{'range': [0, 2], 'color': "lightgray"},
                                {'range': [2, 5], 'color': "gray"}]}
            ), row=1, col=1)
            
            # MAE
            fig.add_trace(go.Indicator(
                mode="gauge+number",
                value=metrics.get('mae', 0),
                title={'text': "MAE"},
                gauge={'axis': {'range': [None, 3]},
                       'bar': {'color': self.color_palette['warning']},
                       'steps': [{'range': [0, 1.5], 'color': "lightgray"},
                                {'range': [1.5, 3], 'color': "gray"}]}
            ), row=1, col=2)
            
            # R² Score
            fig.add_trace(go.Indicator(
                mode="gauge+number",
                value=metrics.get('r2', 0),
                title={'text': "R² Score"},
                gauge={'axis': {'range': [0, 1]},
                       'bar': {'color': self.color_palette['success']},
                       'steps': [{'range': [0, 0.5], 'color': "lightgray"},
                                {'range': [0.5, 0.8], 'color': "yellow"},
                                {'range': [0.8, 1], 'color': "lightgreen"}]}
            ), row=1, col=3)
            
            # MAPE
            fig.add_trace(go.Indicator(
                mode="gauge+number",
                value=metrics.get('mape', 0),
                title={'text': "MAPE (%)"},
                gauge={'axis': {'range': [0, 10]},
                       'bar': {'color': self.color_palette['info']},
                       'steps': [{'range': [0, 2], 'color': "lightgreen"},
                                {'range': [2, 5], 'color': "yellow"},
                                {'range': [5, 10], 'color': "lightgray"}]}
            ), row=2, col=1)
            
            # Directional Accuracy
            fig.add_trace(go.Indicator(
                mode="gauge+number",
                value=metrics.get('directional_accuracy', 0),
                title={'text': "Directional Accuracy (%)"},
                gauge={'axis': {'range': [0, 100]},
                       'bar': {'color': self.color_palette['primary']},
                       'steps': [{'range': [0, 50], 'color': "lightgray"},
                                {'range': [50, 70], 'color': "yellow"},
                                {'range': [70, 100], 'color': "lightgreen"}]}
            ), row=2, col=2)
            
            # Confidence
            fig.add_trace(go.Indicator(
                mode="gauge+number",
                value=metrics.get('confidence', 0),
                title={'text': "Confidence (%)"},
                gauge={'axis': {'range': [0, 100]},
                       'bar': {'color': self.color_palette['success']},
                       'steps': [{'range': [0, 60], 'color': "lightgray"},
                                {'range': [60, 80], 'color': "yellow"},
                                {'range': [80, 100], 'color': "lightgreen"}]}
            ), row=2, col=3)
            
            fig.update_layout(
                title=title,
                template="plotly_white",
                height=600
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating metrics dashboard: {e}")
            return self._create_error_chart("Error creating metrics dashboard")
    
    def create_model_comparison_chart(self, comparison_results: Dict[str, Dict[str, Any]], 
                                    title: str = "Model Comparison") -> go.Figure:
        """Create model comparison chart"""
        try:
            models = list(comparison_results.keys())
            predictions = [comparison_results[model].get('prediction', 0) for model in models]
            confidences = [comparison_results[model].get('confidence', 0) for model in models]
            
            fig = go.Figure()
            
            # Add prediction bars
            fig.add_trace(go.Bar(
                x=models,
                y=predictions,
                name='Predictions',
                marker_color=self.color_palette['primary'],
                text=[f"{pred:.2f}" for pred in predictions],
                textposition='auto'
            ))
            
            # Add confidence as secondary y-axis
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=models,
                y=confidences,
                mode='lines+markers',
                name='Confidence',
                line=dict(color=self.color_palette['secondary'], width=3),
                marker=dict(size=8)
            ))
            
            # Create subplot with secondary y-axis
            from plotly.subplots import make_subplots
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            fig.add_trace(go.Bar(
                x=models,
                y=predictions,
                name='Predictions',
                marker_color=self.color_palette['primary'],
                text=[f"{pred:.2f}" for pred in predictions],
                textposition='auto'
            ), secondary_y=False)
            
            fig.add_trace(go.Scatter(
                x=models,
                y=confidences,
                mode='lines+markers',
                name='Confidence (%)',
                line=dict(color=self.color_palette['secondary'], width=3),
                marker=dict(size=8)
            ), secondary_y=True)
            
            fig.update_xaxes(title_text="Models")
            fig.update_yaxes(title_text="Predicted Price", secondary_y=False)
            fig.update_yaxes(title_text="Confidence (%)", secondary_y=True)
            
            fig.update_layout(
                title=title,
                template="plotly_white",
                height=500
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating model comparison chart: {e}")
            return self._create_error_chart("Error creating model comparison chart")
    
    def _create_error_chart(self, message: str) -> go.Figure:
        """Create error chart when data is not available"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font_size=16, font_color="red"
        )
        fig.update_layout(
            xaxis={'visible': False},
            yaxis={'visible': False},
            template="plotly_white",
            height=300
        )
        return fig

def main():
    """Test the visualizer module"""
    visualizer = StreamlitVisualizer()
    
    # Create sample data
    dates = pd.date_range('2024-01-01', '2024-01-31', freq='D')
    sample_data = pd.DataFrame({
        'Date': dates,
        'Close': np.random.randn(len(dates)).cumsum() + 100,
        'Volume': np.random.randint(1000, 10000, len(dates)),
        'Sentiment_Score': np.random.normal(0, 0.3, len(dates)),
        'Volatility': np.random.exponential(0.1, len(dates))
    })
    
    print("Testing visualizer module...")
    
    # Test price chart
    price_chart = visualizer.create_price_chart(sample_data)
    print("Price chart created")
    
    # Test metrics dashboard
    metrics = {'rmse': 1.5, 'mae': 1.2, 'r2': 0.85, 'mape': 2.1, 'directional_accuracy': 88, 'confidence': 85}
    metrics_chart = visualizer.create_metrics_dashboard(metrics)
    print("Metrics dashboard created")

if __name__ == "__main__":
    main()

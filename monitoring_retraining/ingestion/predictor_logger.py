"""
Predictor Logger - Logs incoming requests, inputs, predictions, and ground truth.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


class PredictorLogger:
    """Logs prediction requests and responses with ground truth tracking."""
    
    def __init__(self, log_dir: str = "monitoring_retraining/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
    def log_inference(
        self,
        symbol: str,
        model_name: str,
        model_version: str,
        prediction: float,
        latency_ms: float,
        feature_summary: Dict[str, Any],
        request_id: Optional[str] = None,
        confidence: Optional[float] = None,
        ground_truth: Optional[float] = None,
    ) -> str:
        """Log a single inference request."""
        if request_id is None:
            request_id = str(uuid.uuid4())
            
        # Create feature hash for drift detection
        feature_hash = self._hash_features(feature_summary)
        
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "request_id": request_id,
            "symbol": symbol,
            "model_name": model_name,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "feature_hash": feature_hash,
            "feature_summary": json.dumps(feature_summary),
            "ground_truth": ground_truth,
            "has_ground_truth": ground_truth is not None,
        }
        
        # Write to daily partitioned parquet
        self._write_log_entry(log_entry)
        
        return request_id
    
    def append_ground_truth(self, request_id: str, ground_truth: float) -> bool:
        """Append ground truth to existing log entry."""
        try:
            # Find the log file containing this request
            log_files = list(self.log_dir.glob("predictions_*.parquet"))
            
            for log_file in sorted(log_files, reverse=True):  # Check recent files first
                df = pd.read_parquet(log_file)
                if request_id in df["request_id"].values:
                    # Update the entry
                    mask = df["request_id"] == request_id
                    df.loc[mask, "ground_truth"] = ground_truth
                    df.loc[mask, "has_ground_truth"] = True
                    
                    # Write back
                    df.to_parquet(log_file, index=False)
                    logger.info(f"Updated ground truth for request {request_id}")
                    return True
                    
            logger.warning(f"Request {request_id} not found in logs")
            return False
            
        except Exception as e:
            logger.error(f"Failed to append ground truth: {e}")
            return False
    
    def get_recent_logs(self, days: int = 7) -> pd.DataFrame:
        """Get recent logs for analysis."""
        end_date = datetime.utcnow()
        start_date = end_date.replace(hour=0, minute=0, second=0, microsecond=0)
        
        all_logs = []
        for i in range(days):
            date = start_date.replace(day=start_date.day - i)
            log_file = self.log_dir / f"predictions_{date.strftime('%Y%m%d')}.parquet"
            
            if log_file.exists():
                try:
                    df = pd.read_parquet(log_file)
                    all_logs.append(df)
                except Exception as e:
                    logger.error(f"Failed to read {log_file}: {e}")
        
        if all_logs:
            return pd.concat(all_logs, ignore_index=True)
        else:
            return pd.DataFrame()
    
    def export_for_retraining(self, output_dir: str, days: int = 30) -> str:
        """Export logs for retraining data preparation."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logs_df = self.get_recent_logs(days)
        
        if logs_df.empty:
            logger.warning("No logs found for export")
            return ""
        
        # Filter to only entries with ground truth
        complete_logs = logs_df[logs_df["has_ground_truth"]].copy()
        
        if complete_logs.empty:
            logger.warning("No complete logs (with ground truth) found")
            return ""
        
        # Export to CSV for retraining
        export_file = output_path / f"retraining_data_{datetime.utcnow().strftime('%Y%m%d')}.csv"
        complete_logs.to_csv(export_file, index=False)
        
        logger.info(f"Exported {len(complete_logs)} complete logs to {export_file}")
        return str(export_file)
    
    def _hash_features(self, feature_summary: Dict[str, Any]) -> str:
        """Create hash of feature summary for drift detection."""
        feature_str = json.dumps(feature_summary, sort_keys=True)
        return hashlib.md5(feature_str.encode()).hexdigest()
    
    def _write_log_entry(self, log_entry: Dict[str, Any]) -> None:
        """Write log entry to daily partitioned parquet file."""
        today = datetime.utcnow().strftime("%Y%m%d")
        log_file = self.log_dir / f"predictions_{today}.parquet"
        
        # Convert to DataFrame
        df = pd.DataFrame([log_entry])
        
        if log_file.exists():
            # Append to existing file
            existing_df = pd.read_parquet(log_file)
            combined_df = pd.concat([existing_df, df], ignore_index=True)
            combined_df.to_parquet(log_file, index=False)
        else:
            # Create new file
            df.to_parquet(log_file, index=False)
        
        logger.debug(f"Logged prediction for {log_entry['symbol']} with request_id {log_entry['request_id']}")


class PredictionSink:
    """Alternative sink for high-throughput logging."""
    
    def __init__(self, sink_type: str = "parquet", **kwargs):
        self.sink_type = sink_type
        self.config = kwargs
        
    def write_batch(self, logs: List[Dict[str, Any]]) -> None:
        """Write batch of logs."""
        if self.sink_type == "parquet":
            self._write_parquet_batch(logs)
        elif self.sink_type == "csv":
            self._write_csv_batch(logs)
        else:
            raise ValueError(f"Unsupported sink type: {self.sink_type}")
    
    def _write_parquet_batch(self, logs: List[Dict[str, Any]]) -> None:
        """Write batch to parquet."""
        if not logs:
            return
            
        df = pd.DataFrame(logs)
        today = datetime.utcnow().strftime("%Y%m%d")
        log_file = Path(self.config.get("log_dir", "monitoring_retraining/logs")) / f"predictions_{today}.parquet"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        if log_file.exists():
            existing_df = pd.read_parquet(log_file)
            combined_df = pd.concat([existing_df, df], ignore_index=True)
            combined_df.to_parquet(log_file, index=False)
        else:
            df.to_parquet(log_file, index=False)
    
    def _write_csv_batch(self, logs: List[Dict[str, Any]]) -> None:
        """Write batch to CSV."""
        if not logs:
            return
            
        df = pd.DataFrame(logs)
        today = datetime.utcnow().strftime("%Y%m%d")
        log_file = Path(self.config.get("log_dir", "monitoring_retraining/logs")) / f"predictions_{today}.csv"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        if log_file.exists():
            df.to_csv(log_file, mode='a', header=False, index=False)
        else:
            df.to_csv(log_file, index=False)

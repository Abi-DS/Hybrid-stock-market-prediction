"""
Prediction Sink - Writes prediction logs to append-only store.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


class PredictionSink(ABC):
    """Abstract base class for prediction sinks."""
    
    @abstractmethod
    def write(self, data: Dict[str, Any]) -> None:
        """Write a single prediction log entry."""
        pass
    
    @abstractmethod
    def write_batch(self, data: List[Dict[str, Any]]) -> None:
        """Write a batch of prediction log entries."""
        pass
    
    @abstractmethod
    def read_recent(self, days: int = 7) -> pd.DataFrame:
        """Read recent prediction logs."""
        pass


class ParquetSink(PredictionSink):
    """Parquet-based append-only sink with daily partitioning."""
    
    def __init__(self, base_path: str = "monitoring_retraining/logs"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        
    def write(self, data: Dict[str, Any]) -> None:
        """Write single entry to parquet."""
        self.write_batch([data])
    
    def write_batch(self, data: List[Dict[str, Any]]) -> None:
        """Write batch to daily partitioned parquet."""
        if not data:
            return
            
        df = pd.DataFrame(data)
        today = pd.Timestamp.now().strftime("%Y%m%d")
        log_file = self.base_path / f"predictions_{today}.parquet"
        
        if log_file.exists():
            existing_df = pd.read_parquet(log_file)
            combined_df = pd.concat([existing_df, df], ignore_index=True)
            combined_df.to_parquet(log_file, index=False)
        else:
            df.to_parquet(log_file, index=False)
        
        logger.debug(f"Wrote {len(data)} entries to {log_file}")
    
    def read_recent(self, days: int = 7) -> pd.DataFrame:
        """Read recent logs from parquet files."""
        all_logs = []
        
        for i in range(days):
            date = pd.Timestamp.now() - pd.Timedelta(days=i)
            log_file = self.base_path / f"predictions_{date.strftime('%Y%m%d')}.parquet"
            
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


class CSVSink(PredictionSink):
    """CSV-based append-only sink."""
    
    def __init__(self, base_path: str = "monitoring_retraining/logs"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        
    def write(self, data: Dict[str, Any]) -> None:
        """Write single entry to CSV."""
        self.write_batch([data])
    
    def write_batch(self, data: List[Dict[str, Any]]) -> None:
        """Write batch to daily partitioned CSV."""
        if not data:
            return
            
        df = pd.DataFrame(data)
        today = pd.Timestamp.now().strftime("%Y%m%d")
        log_file = self.base_path / f"predictions_{today}.csv"
        
        if log_file.exists():
            df.to_csv(log_file, mode='a', header=False, index=False)
        else:
            df.to_csv(log_file, index=False)
        
        logger.debug(f"Wrote {len(data)} entries to {log_file}")
    
    def read_recent(self, days: int = 7) -> pd.DataFrame:
        """Read recent logs from CSV files."""
        all_logs = []
        
        for i in range(days):
            date = pd.Timestamp.now() - pd.Timedelta(days=i)
            log_file = self.base_path / f"predictions_{date.strftime('%Y%m%d')}.csv"
            
            if log_file.exists():
                try:
                    df = pd.read_csv(log_file)
                    all_logs.append(df)
                except Exception as e:
                    logger.error(f"Failed to read {log_file}: {e}")
        
        if all_logs:
            return pd.concat(all_logs, ignore_index=True)
        else:
            return pd.DataFrame()


class PostgresSink(PredictionSink):
    """PostgreSQL-based sink (requires psycopg2)."""
    
    def __init__(self, connection_string: str, table_name: str = "prediction_logs"):
        self.connection_string = connection_string
        self.table_name = table_name
        self._ensure_table_exists()
    
    def _ensure_table_exists(self) -> None:
        """Create table if it doesn't exist."""
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
            
            conn = psycopg2.connect(self.connection_string)
            cursor = conn.cursor()
            
            create_table_sql = f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                request_id VARCHAR(255) UNIQUE,
                symbol VARCHAR(50),
                model_name VARCHAR(100),
                model_version VARCHAR(50),
                prediction FLOAT,
                confidence FLOAT,
                latency_ms FLOAT,
                feature_hash VARCHAR(255),
                feature_summary JSONB,
                ground_truth FLOAT,
                has_ground_truth BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_{self.table_name}_timestamp ON {self.table_name}(timestamp);
            CREATE INDEX IF NOT EXISTS idx_{self.table_name}_request_id ON {self.table_name}(request_id);
            CREATE INDEX IF NOT EXISTS idx_{self.table_name}_symbol ON {self.table_name}(symbol);
            """
            
            cursor.execute(create_table_sql)
            conn.commit()
            cursor.close()
            conn.close()
            
        except ImportError:
            logger.error("psycopg2 not installed. Cannot use PostgresSink.")
            raise
        except Exception as e:
            logger.error(f"Failed to create table: {e}")
            raise
    
    def write(self, data: Dict[str, Any]) -> None:
        """Write single entry to PostgreSQL."""
        self.write_batch([data])
    
    def write_batch(self, data: List[Dict[str, Any]]) -> None:
        """Write batch to PostgreSQL."""
        if not data:
            return
            
        try:
            import psycopg2
            from psycopg2.extras import execute_values
            
            conn = psycopg2.connect(self.connection_string)
            cursor = conn.cursor()
            
            # Prepare data for insertion
            columns = [
                'request_id', 'symbol', 'model_name', 'model_version',
                'prediction', 'confidence', 'latency_ms', 'feature_hash',
                'feature_summary', 'ground_truth', 'has_ground_truth'
            ]
            
            values = []
            for entry in data:
                row = [
                    entry.get('request_id'),
                    entry.get('symbol'),
                    entry.get('model_name'),
                    entry.get('model_version'),
                    entry.get('prediction'),
                    entry.get('confidence'),
                    entry.get('latency_ms'),
                    entry.get('feature_hash'),
                    entry.get('feature_summary'),
                    entry.get('ground_truth'),
                    entry.get('has_ground_truth', False)
                ]
                values.append(row)
            
            # Insert with conflict resolution
            insert_sql = f"""
            INSERT INTO {self.table_name} ({', '.join(columns)})
            VALUES %s
            ON CONFLICT (request_id) DO UPDATE SET
                ground_truth = EXCLUDED.ground_truth,
                has_ground_truth = EXCLUDED.has_ground_truth
            """
            
            execute_values(cursor, insert_sql, values)
            conn.commit()
            cursor.close()
            conn.close()
            
            logger.debug(f"Wrote {len(data)} entries to PostgreSQL")
            
        except Exception as e:
            logger.error(f"Failed to write to PostgreSQL: {e}")
            raise
    
    def read_recent(self, days: int = 7) -> pd.DataFrame:
        """Read recent logs from PostgreSQL."""
        try:
            import psycopg2
            
            conn = psycopg2.connect(self.connection_string)
            
            query = f"""
            SELECT * FROM {self.table_name}
            WHERE timestamp >= NOW() - INTERVAL '{days} days'
            ORDER BY timestamp DESC
            """
            
            df = pd.read_sql(query, conn)
            conn.close()
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to read from PostgreSQL: {e}")
            return pd.DataFrame()


def create_sink(sink_type: str = "parquet", **kwargs) -> PredictionSink:
    """Factory function to create appropriate sink."""
    if sink_type == "parquet":
        return ParquetSink(**kwargs)
    elif sink_type == "csv":
        return CSVSink(**kwargs)
    elif sink_type == "postgres":
        return PostgresSink(**kwargs)
    else:
        raise ValueError(f"Unsupported sink type: {sink_type}")

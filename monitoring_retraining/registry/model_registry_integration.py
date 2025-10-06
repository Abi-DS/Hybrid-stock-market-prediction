"""
Model Registry Integration - Integrates with ModelRegistry for candidate model management.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Simple local model registry for candidate model management."""
    
    def __init__(self, registry_path: str = "monitoring_retraining/registry"):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)
        
        # Registry files
        self.candidates_file = self.registry_path / "candidates.json"
        self.production_file = self.registry_path / "production.json"
        self.audit_file = self.registry_path / "audit.json"
        
        # Initialize registry files
        self._initialize_registry()
    
    def _initialize_registry(self) -> None:
        """Initialize registry files if they don't exist."""
        
        # Initialize candidates registry
        if not self.candidates_file.exists():
            with open(self.candidates_file, 'w') as f:
                json.dump({}, f)
        
        # Initialize production registry
        if not self.production_file.exists():
            with open(self.production_file, 'w') as f:
                json.dump({}, f)
        
        # Initialize audit log
        if not self.audit_file.exists():
            with open(self.audit_file, 'w') as f:
                json.dump([], f)
    
    def register_candidate(
        self,
        model_path: str,
        metadata: Dict[str, Any],
        model_id: Optional[str] = None
    ) -> str:
        """Register a candidate model."""
        
        if model_id is None:
            model_id = f"candidate_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Copy model file to registry
        model_filename = f"{model_id}.pth"
        registry_model_path = self.registry_path / "models" / model_filename
        registry_model_path.parent.mkdir(parents=True, exist_ok=True)
        
        shutil.copy2(model_path, registry_model_path)
        
        # Create candidate record
        candidate_record = {
            "model_id": model_id,
            "model_path": str(registry_model_path),
            "original_path": model_path,
            "metadata": metadata,
            "status": "candidate",
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }
        
        # Load existing candidates
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        # Add new candidate
        candidates[model_id] = candidate_record
        
        # Save updated candidates
        with open(self.candidates_file, 'w') as f:
            json.dump(candidates, f, indent=2)
        
        # Log to audit
        self._log_audit_event("register_candidate", {
            "model_id": model_id,
            "model_name": metadata.get("model_name", "unknown"),
            "version": metadata.get("version", "unknown")
        })
        
        logger.info(f"Registered candidate model: {model_id}")
        return model_id
    
    def promote_to_prod(self, model_id: str, promoted_by: str = "system") -> bool:
        """Promote candidate model to production."""
        
        # Load candidates
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        if model_id not in candidates:
            logger.error(f"Candidate model {model_id} not found")
            return False
        
        candidate = candidates[model_id]
        
        # Update candidate status
        candidate["status"] = "production"
        candidate["promoted_at"] = datetime.now().isoformat()
        candidate["promoted_by"] = promoted_by
        candidate["updated_at"] = datetime.now().isoformat()
        
        # Save updated candidates
        with open(self.candidates_file, 'w') as f:
            json.dump(candidates, f, indent=2)
        
        # Update production registry
        production_record = {
            "model_id": model_id,
            "model_path": candidate["model_path"],
            "metadata": candidate["metadata"],
            "promoted_at": datetime.now().isoformat(),
            "promoted_by": promoted_by
        }
        
        with open(self.production_file, 'w') as f:
            json.dump(production_record, f, indent=2)
        
        # Log to audit
        self._log_audit_event("promote_to_prod", {
            "model_id": model_id,
            "model_name": candidate["metadata"].get("model_name", "unknown"),
            "version": candidate["metadata"].get("version", "unknown"),
            "promoted_by": promoted_by
        })
        
        logger.info(f"Promoted model {model_id} to production")
        return True
    
    def promote_canary(
        self,
        model_id: str,
        traffic_split: float = 0.1,
        promoted_by: str = "system"
    ) -> bool:
        """Promote candidate model to canary deployment."""
        
        # Load candidates
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        if model_id not in candidates:
            logger.error(f"Candidate model {model_id} not found")
            return False
        
        candidate = candidates[model_id]
        
        # Update candidate status
        candidate["status"] = "canary"
        candidate["canary_split"] = traffic_split
        candidate["promoted_at"] = datetime.now().isoformat()
        candidate["promoted_by"] = promoted_by
        candidate["updated_at"] = datetime.now().isoformat()
        
        # Save updated candidates
        with open(self.candidates_file, 'w') as f:
            json.dump(candidates, f, indent=2)
        
        # Log to audit
        self._log_audit_event("promote_canary", {
            "model_id": model_id,
            "model_name": candidate["metadata"].get("model_name", "unknown"),
            "version": candidate["metadata"].get("version", "unknown"),
            "traffic_split": traffic_split,
            "promoted_by": promoted_by
        })
        
        logger.info(f"Promoted model {model_id} to canary with {traffic_split:.1%} traffic")
        return True
    
    def rollback_to(self, model_id: str, rolled_back_by: str = "system") -> bool:
        """Rollback to a previous model version."""
        
        # Load candidates
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        if model_id not in candidates:
            logger.error(f"Model {model_id} not found")
            return False
        
        model = candidates[model_id]
        
        # Update production registry
        production_record = {
            "model_id": model_id,
            "model_path": model["model_path"],
            "metadata": model["metadata"],
            "promoted_at": datetime.now().isoformat(),
            "promoted_by": rolled_back_by,
            "rollback": True
        }
        
        with open(self.production_file, 'w') as f:
            json.dump(production_record, f, indent=2)
        
        # Log to audit
        self._log_audit_event("rollback", {
            "model_id": model_id,
            "model_name": model["metadata"].get("model_name", "unknown"),
            "version": model["metadata"].get("version", "unknown"),
            "rolled_back_by": rolled_back_by
        })
        
        logger.info(f"Rolled back to model {model_id}")
        return True
    
    def get_current(self) -> Optional[Dict[str, Any]]:
        """Get current production model."""
        
        if not self.production_file.exists():
            return None
        
        try:
            with open(self.production_file, 'r') as f:
                production = json.load(f)
            return production
        except Exception as e:
            logger.error(f"Failed to load production model: {e}")
            return None
    
    def get_candidate(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get candidate model by ID."""
        
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        return candidates.get(model_id)
    
    def list_candidates(
        self,
        status: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List candidate models."""
        
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        # Filter by status if specified
        if status:
            candidates = {k: v for k, v in candidates.items() if v.get("status") == status}
        
        # Sort by creation date (newest first)
        sorted_candidates = sorted(
            candidates.values(),
            key=lambda x: x.get("created_at", ""),
            reverse=True
        )
        
        return sorted_candidates[:limit]
    
    def get_audit_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get audit log entries."""
        
        with open(self.audit_file, 'r') as f:
            audit_log = json.load(f)
        
        # Return most recent entries
        return audit_log[-limit:] if audit_log else []
    
    def _log_audit_event(self, event_type: str, details: Dict[str, Any]) -> None:
        """Log an audit event."""
        
        audit_entry = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "details": details
        }
        
        # Load existing audit log
        with open(self.audit_file, 'r') as f:
            audit_log = json.load(f)
        
        # Add new entry
        audit_log.append(audit_entry)
        
        # Save updated audit log
        with open(self.audit_file, 'w') as f:
            json.dump(audit_log, f, indent=2)
    
    def cleanup_old_candidates(self, days_to_keep: int = 30) -> int:
        """Clean up old candidate models."""
        
        cutoff_date = datetime.now().timestamp() - (days_to_keep * 24 * 60 * 60)
        cleaned_count = 0
        
        # Load candidates
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        # Find old candidates
        old_candidates = []
        for model_id, candidate in candidates.items():
            created_at = datetime.fromisoformat(candidate.get("created_at", "1970-01-01"))
            if created_at.timestamp() < cutoff_date and candidate.get("status") != "production":
                old_candidates.append(model_id)
        
        # Remove old candidates
        for model_id in old_candidates:
            candidate = candidates[model_id]
            
            # Remove model file
            model_path = Path(candidate["model_path"])
            if model_path.exists():
                model_path.unlink()
            
            # Remove from registry
            del candidates[model_id]
            cleaned_count += 1
        
        # Save updated candidates
        with open(self.candidates_file, 'w') as f:
            json.dump(candidates, f, indent=2)
        
        # Log cleanup
        self._log_audit_event("cleanup_old_candidates", {
            "cleaned_count": cleaned_count,
            "days_to_keep": days_to_keep
        })
        
        logger.info(f"Cleaned up {cleaned_count} old candidate models")
        return cleaned_count
    
    def get_model_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of model metrics across all candidates."""
        
        with open(self.candidates_file, 'r') as f:
            candidates = json.load(f)
        
        metrics_summary = {
            "total_candidates": len(candidates),
            "by_status": {},
            "by_model_type": {},
            "performance_ranges": {}
        }
        
        # Count by status
        for candidate in candidates.values():
            status = candidate.get("status", "unknown")
            metrics_summary["by_status"][status] = metrics_summary["by_status"].get(status, 0) + 1
        
        # Count by model type
        for candidate in candidates.values():
            model_name = candidate.get("metadata", {}).get("model_name", "unknown")
            metrics_summary["by_model_type"][model_name] = metrics_summary["by_model_type"].get(model_name, 0) + 1
        
        # Performance ranges
        rmse_values = []
        r2_values = []
        
        for candidate in candidates.values():
            metrics = candidate.get("metadata", {}).get("metrics", {})
            if "rmse" in metrics:
                rmse_values.append(metrics["rmse"])
            if "r2" in metrics:
                r2_values.append(metrics["r2"])
        
        if rmse_values:
            metrics_summary["performance_ranges"]["rmse"] = {
                "min": min(rmse_values),
                "max": max(rmse_values),
                "mean": sum(rmse_values) / len(rmse_values)
            }
        
        if r2_values:
            metrics_summary["performance_ranges"]["r2"] = {
                "min": min(r2_values),
                "max": max(r2_values),
                "mean": sum(r2_values) / len(r2_values)
            }
        
        return metrics_summary


class CandidateDB:
    """Local database for candidate models and validation metrics."""
    
    def __init__(self, db_path: str = "monitoring_retraining/registry/candidates.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._initialize_db()
    
    def _initialize_db(self) -> None:
        """Initialize SQLite database."""
        try:
            import sqlite3
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create candidates table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS candidates (
                    id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    metrics TEXT NOT NULL,
                    validation_result TEXT,
                    status TEXT DEFAULT 'candidate',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create validation_results table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS validation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id TEXT NOT NULL,
                    test_name TEXT NOT NULL,
                    test_result TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
                )
            """)
            
            conn.commit()
            conn.close()
            
        except ImportError:
            logger.warning("SQLite not available, using JSON-based storage")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
    
    def store_candidate(
        self,
        candidate_id: str,
        model_name: str,
        version: str,
        model_path: str,
        metrics: Dict[str, Any],
        validation_result: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Store candidate model in database."""
        try:
            import sqlite3
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR REPLACE INTO candidates 
                (id, model_name, version, model_path, metrics, validation_result, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                candidate_id,
                model_name,
                version,
                model_path,
                json.dumps(metrics),
                json.dumps(validation_result) if validation_result else None
            ))
            
            conn.commit()
            conn.close()
            
            return True
            
        except ImportError:
            # Fallback to JSON storage
            return self._store_candidate_json(
                candidate_id, model_name, version, model_path, metrics, validation_result
            )
        except Exception as e:
            logger.error(f"Failed to store candidate: {e}")
            return False
    
    def _store_candidate_json(
        self,
        candidate_id: str,
        model_name: str,
        version: str,
        model_path: str,
        metrics: Dict[str, Any],
        validation_result: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Fallback JSON storage for candidates."""
        try:
            candidates_file = self.db_path.parent / "candidates_db.json"
            
            if candidates_file.exists():
                with open(candidates_file, 'r') as f:
                    candidates = json.load(f)
            else:
                candidates = {}
            
            candidates[candidate_id] = {
                "model_name": model_name,
                "version": version,
                "model_path": model_path,
                "metrics": metrics,
                "validation_result": validation_result,
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat()
            }
            
            with open(candidates_file, 'w') as f:
                json.dump(candidates, f, indent=2)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to store candidate in JSON: {e}")
            return False
    
    def get_candidate_metrics(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """Get metrics for a specific candidate."""
        try:
            import sqlite3
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("SELECT metrics FROM candidates WHERE id = ?", (candidate_id,))
            result = cursor.fetchone()
            
            conn.close()
            
            if result:
                return json.loads(result[0])
            return None
            
        except ImportError:
            # Fallback to JSON
            return self._get_candidate_metrics_json(candidate_id)
        except Exception as e:
            logger.error(f"Failed to get candidate metrics: {e}")
            return None
    
    def _get_candidate_metrics_json(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """Fallback JSON retrieval for candidate metrics."""
        try:
            candidates_file = self.db_path.parent / "candidates_db.json"
            
            if not candidates_file.exists():
                return None
            
            with open(candidates_file, 'r') as f:
                candidates = json.load(f)
            
            candidate = candidates.get(candidate_id)
            return candidate.get("metrics") if candidate else None
            
        except Exception as e:
            logger.error(f"Failed to get candidate metrics from JSON: {e}")
            return None

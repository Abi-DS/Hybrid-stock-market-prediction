"""
Alert Manager - Manages and sends alerts for drift or performance issues.
"""

from __future__ import annotations

import json
import logging
import smtplib
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


class AlertManager:
    """Manages alerts and notifications for monitoring system."""
    
    def __init__(
        self,
        slack_webhook_url: Optional[str] = None,
        email_config: Optional[Dict[str, str]] = None,
        webhook_urls: Optional[List[str]] = None
    ):
        self.slack_webhook_url = slack_webhook_url
        self.email_config = email_config or {}
        self.webhook_urls = webhook_urls or []
        
        # Alert severity levels
        self.severity_levels = {
            "critical": {"color": "#FF0000", "priority": 1},
            "high": {"color": "#FF8C00", "priority": 2},
            "medium": {"color": "#FFD700", "priority": 3},
            "low": {"color": "#32CD32", "priority": 4},
            "info": {"color": "#87CEEB", "priority": 5}
        }
    
    def send_alert(
        self,
        title: str,
        message: str,
        severity: str = "medium",
        metadata: Optional[Dict[str, Any]] = None,
        channels: Optional[List[str]] = None
    ) -> Dict[str, bool]:
        """Send alert to configured channels."""
        if channels is None:
            channels = ["slack", "email", "webhook"]
        
        results = {}
        
        # Prepare alert data
        alert_data = {
            "title": title,
            "message": message,
            "severity": severity,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {}
        }
        
        # Send to Slack
        if "slack" in channels and self.slack_webhook_url:
            results["slack"] = self._send_slack_alert(alert_data)
        
        # Send email
        if "email" in channels and self.email_config:
            results["email"] = self._send_email_alert(alert_data)
        
        # Send webhook
        if "webhook" in channels and self.webhook_urls:
            results["webhook"] = self._send_webhook_alert(alert_data)
        
        return results
    
    def send_drift_alert(
        self,
        drift_type: str,
        features: List[str],
        severity: str,
        drift_scores: Optional[Dict[str, float]] = None
    ) -> Dict[str, bool]:
        """Send drift detection alert."""
        title = f"🚨 Data Drift Detected - {drift_type.title()}"
        
        message = f"""
**Drift Type:** {drift_type}
**Severity:** {severity.upper()}
**Affected Features:** {', '.join(features[:5])}{'...' if len(features) > 5 else ''}
**Timestamp:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}

**Recommended Actions:**
- Review feature distributions
- Check data pipeline integrity
- Consider model retraining
- Investigate data source changes
"""
        
        if drift_scores:
            message += "\n**Drift Scores:**\n"
            for feature, score in list(drift_scores.items())[:5]:
                message += f"- {feature}: {score:.3f}\n"
        
        metadata = {
            "drift_type": drift_type,
            "features": features,
            "drift_scores": drift_scores,
            "alert_type": "drift_detection"
        }
        
        return self.send_alert(title, message, severity, metadata)
    
    def send_performance_alert(
        self,
        model: str,
        version: str,
        metric: str,
        current_value: float,
        baseline_value: float,
        degradation: float
    ) -> Dict[str, bool]:
        """Send model performance degradation alert."""
        title = f"📉 Model Performance Degradation - {model}"
        
        message = f"""
**Model:** {model} v{version}
**Metric:** {metric}
**Current Value:** {current_value:.4f}
**Baseline Value:** {baseline_value:.4f}
**Degradation:** {degradation:.1%}
**Timestamp:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}

**Recommended Actions:**
- Investigate model performance
- Check input data quality
- Consider model retraining
- Review feature engineering
"""
        
        severity = "critical" if degradation > 0.3 else "high" if degradation > 0.2 else "medium"
        
        metadata = {
            "model": model,
            "version": version,
            "metric": metric,
            "current_value": current_value,
            "baseline_value": baseline_value,
            "degradation": degradation,
            "alert_type": "performance_degradation"
        }
        
        return self.send_alert(title, message, severity, metadata)
    
    def send_retrain_alert(
        self,
        trigger_reason: str,
        retrain_status: str,
        model_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, bool]:
        """Send retraining alert."""
        title = f"🔄 Model Retraining - {retrain_status.title()}"
        
        message = f"""
**Trigger Reason:** {trigger_reason}
**Status:** {retrain_status}
**Timestamp:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}

**Model Information:**
"""
        
        if model_info:
            for key, value in model_info.items():
                message += f"- {key}: {value}\n"
        
        message += """
**Next Steps:**
- Monitor retraining progress
- Validate new model performance
- Plan deployment strategy
- Update monitoring thresholds
"""
        
        severity = "critical" if retrain_status == "failed" else "high" if retrain_status == "started" else "info"
        
        metadata = {
            "trigger_reason": trigger_reason,
            "retrain_status": retrain_status,
            "model_info": model_info,
            "alert_type": "retraining"
        }
        
        return self.send_alert(title, message, severity, metadata)
    
    def send_system_alert(
        self,
        component: str,
        issue: str,
        error_details: Optional[str] = None
    ) -> Dict[str, bool]:
        """Send system/operational alert."""
        title = f"⚠️ System Alert - {component}"
        
        message = f"""
**Component:** {component}
**Issue:** {issue}
**Timestamp:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
"""
        
        if error_details:
            message += f"\n**Error Details:**\n```\n{error_details}\n```"
        
        message += """
**Recommended Actions:**
- Check system logs
- Verify component health
- Restart if necessary
- Escalate if critical
"""
        
        severity = "critical" if "error" in issue.lower() or "failed" in issue.lower() else "high"
        
        metadata = {
            "component": component,
            "issue": issue,
            "error_details": error_details,
            "alert_type": "system"
        }
        
        return self.send_alert(title, message, severity, metadata)
    
    def _send_slack_alert(self, alert_data: Dict[str, Any]) -> bool:
        """Send alert to Slack webhook."""
        try:
            severity_info = self.severity_levels.get(alert_data["severity"], self.severity_levels["medium"])
            
            slack_payload = {
                "text": alert_data["title"],
                "attachments": [
                    {
                        "color": severity_info["color"],
                        "fields": [
                            {
                                "title": "Message",
                                "value": alert_data["message"],
                                "short": False
                            },
                            {
                                "title": "Severity",
                                "value": alert_data["severity"].upper(),
                                "short": True
                            },
                            {
                                "title": "Timestamp",
                                "value": alert_data["timestamp"],
                                "short": True
                            }
                        ]
                    }
                ]
            }
            
            # Add metadata if available
            if alert_data["metadata"]:
                metadata_text = "\n".join([f"• {k}: {v}" for k, v in alert_data["metadata"].items()])
                slack_payload["attachments"][0]["fields"].append({
                    "title": "Details",
                    "value": metadata_text,
                    "short": False
                })
            
            response = requests.post(
                self.slack_webhook_url,
                json=slack_payload,
                timeout=10
            )
            
            if response.status_code == 200:
                logger.info("Slack alert sent successfully")
                return True
            else:
                logger.error(f"Failed to send Slack alert: {response.status_code}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to send Slack alert: {e}")
            return False
    
    def _send_email_alert(self, alert_data: Dict[str, Any]) -> bool:
        """Send alert via email."""
        try:
            msg = MIMEMultipart()
            msg['From'] = self.email_config.get('from_email')
            msg['To'] = self.email_config.get('to_email')
            msg['Subject'] = f"[{alert_data['severity'].upper()}] {alert_data['title']}"
            
            # Create email body
            body = f"""
{alert_data['message']}

---
Alert Details:
- Severity: {alert_data['severity'].upper()}
- Timestamp: {alert_data['timestamp']}
- Alert Type: {alert_data['metadata'].get('alert_type', 'unknown')}

This is an automated alert from the Stock Forecasting Monitoring System.
"""
            
            msg.attach(MIMEText(body, 'plain'))
            
            # Send email
            server = smtplib.SMTP(
                self.email_config.get('smtp_server', 'localhost'),
                self.email_config.get('smtp_port', 587)
            )
            
            if self.email_config.get('use_tls', True):
                server.starttls()
            
            if self.email_config.get('username') and self.email_config.get('password'):
                server.login(
                    self.email_config['username'],
                    self.email_config['password']
                )
            
            text = msg.as_string()
            server.sendmail(
                self.email_config['from_email'],
                self.email_config['to_email'],
                text
            )
            server.quit()
            
            logger.info("Email alert sent successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
            return False
    
    def _send_webhook_alert(self, alert_data: Dict[str, Any]) -> bool:
        """Send alert to webhook endpoints."""
        success_count = 0
        
        for webhook_url in self.webhook_urls:
            try:
                response = requests.post(
                    webhook_url,
                    json=alert_data,
                    timeout=10,
                    headers={'Content-Type': 'application/json'}
                )
                
                if response.status_code in [200, 201, 202]:
                    success_count += 1
                    logger.info(f"Webhook alert sent to {webhook_url}")
                else:
                    logger.error(f"Failed to send webhook alert to {webhook_url}: {response.status_code}")
                    
            except Exception as e:
                logger.error(f"Failed to send webhook alert to {webhook_url}: {e}")
        
        return success_count > 0
    
    def test_alert_channels(self) -> Dict[str, bool]:
        """Test all configured alert channels."""
        test_alert = {
            "title": "Test Alert",
            "message": "This is a test alert to verify alert channel configuration.",
            "severity": "info",
            "metadata": {"test": True}
        }
        
        results = {}
        
        if self.slack_webhook_url:
            results["slack"] = self._send_slack_alert(test_alert)
        
        if self.email_config:
            results["email"] = self._send_email_alert(test_alert)
        
        if self.webhook_urls:
            results["webhook"] = self._send_webhook_alert(test_alert)
        
        return results


class AlertRule:
    """Defines alert rules and conditions."""
    
    def __init__(
        self,
        name: str,
        condition: str,
        severity: str,
        channels: List[str],
        cooldown_minutes: int = 60
    ):
        self.name = name
        self.condition = condition
        self.severity = severity
        self.channels = channels
        self.cooldown_minutes = cooldown_minutes
        self.last_triggered = None
    
    def should_trigger(self, current_time: datetime) -> bool:
        """Check if alert should trigger (considering cooldown)."""
        if self.last_triggered is None:
            return True
        
        time_since_last = (current_time - self.last_triggered).total_seconds() / 60
        return time_since_last >= self.cooldown_minutes
    
    def mark_triggered(self, current_time: datetime) -> None:
        """Mark alert as triggered."""
        self.last_triggered = current_time


class AlertRuleManager:
    """Manages alert rules and their execution."""
    
    def __init__(self, alert_manager: AlertManager):
        self.alert_manager = alert_manager
        self.rules = {}
    
    def add_rule(self, rule: AlertRule) -> None:
        """Add an alert rule."""
        self.rules[rule.name] = rule
    
    def evaluate_rules(self, metrics: Dict[str, Any]) -> List[str]:
        """Evaluate all rules against current metrics."""
        triggered_rules = []
        current_time = datetime.utcnow()
        
        for rule_name, rule in self.rules.items():
            if not rule.should_trigger(current_time):
                continue
            
            # Simple condition evaluation (can be extended)
            if self._evaluate_condition(rule.condition, metrics):
                self.alert_manager.send_alert(
                    title=f"Alert: {rule.name}",
                    message=f"Alert condition triggered: {rule.condition}",
                    severity=rule.severity,
                    channels=rule.channels
                )
                
                rule.mark_triggered(current_time)
                triggered_rules.append(rule_name)
        
        return triggered_rules
    
    def _evaluate_condition(self, condition: str, metrics: Dict[str, Any]) -> bool:
        """Evaluate alert condition (simplified implementation)."""
        try:
            # Replace metric names with values
            for metric_name, value in metrics.items():
                condition = condition.replace(metric_name, str(value))
            
            # Evaluate the condition
            return eval(condition)
        except Exception as e:
            logger.error(f"Failed to evaluate condition '{condition}': {e}")
            return False



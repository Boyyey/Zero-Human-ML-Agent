"""
Monitoring and Logging System
Advanced monitoring, profiling, and performance tracking
"""

import time
import psutil
import logging
import json
import threading
from typing import Dict, Any, List, Optional, Callable, Union
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from contextlib import contextmanager
from functools import wraps
import traceback
import sys
import os
from pathlib import Path

@dataclass
class PerformanceMetrics:
    """Performance metrics data structure"""
    timestamp: datetime
    operation: str
    duration: float
    memory_usage: float
    cpu_usage: float
    peak_memory: float
    success: bool
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class SystemMetrics:
    """System resource metrics"""
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    disk_usage: float
    available_memory: float
    total_memory: float
    process_count: int

class PerformanceProfiler:
    """Advanced performance profiler with memory tracking"""
    
    def __init__(self, log_file: str = "performance.log"):
        self.log_file = log_file
        self.metrics: List[PerformanceMetrics] = []
        self.start_time = None
        self.start_memory = None
        self.peak_memory = 0
        self.logger = logging.getLogger("PerformanceProfiler")
        
        # Setup file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def start_profiling(self, operation: str) -> None:
        """Start profiling an operation"""
        self.start_time = time.time()
        self.start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        self.peak_memory = self.start_memory
        self.current_operation = operation
        
        self.logger.info(f"Starting operation: {operation}")
    
    def end_profiling(self, success: bool = True, error_message: str = None, 
                     metadata: Dict[str, Any] = None) -> PerformanceMetrics:
        """End profiling and record metrics"""
        if self.start_time is None:
            raise ValueError("No profiling session active")
        
        end_time = time.time()
        duration = end_time - self.start_time
        
        current_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        memory_usage = current_memory - self.start_memory
        
        cpu_usage = psutil.Process().cpu_percent()
        
        metrics = PerformanceMetrics(
            timestamp=datetime.now(),
            operation=self.current_operation,
            duration=duration,
            memory_usage=memory_usage,
            cpu_usage=cpu_usage,
            peak_memory=self.peak_memory,
            success=success,
            error_message=error_message,
            metadata=metadata or {}
        )
        
        self.metrics.append(metrics)
        
        status = "SUCCESS" if success else "FAILED"
        self.logger.info(
            f"Operation {self.current_operation} {status} - "
            f"Duration: {duration:.2f}s, Memory: {memory_usage:.2f}MB, "
            f"CPU: {cpu_usage:.1f}%"
        )
        
        # Reset profiling state
        self.start_time = None
        self.start_memory = None
        self.peak_memory = 0
        self.current_operation = None
        
        return metrics
    
    @contextmanager
    def profile_operation(self, operation: str, metadata: Dict[str, Any] = None):
        """Context manager for profiling operations"""
        self.start_profiling(operation)
        success = True
        error_message = None
        
        try:
            yield
        except Exception as e:
            success = False
            error_message = str(e)
            self.logger.error(f"Operation {operation} failed: {error_message}")
            raise
        finally:
            self.end_profiling(success, error_message, metadata)
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of all metrics"""
        if not self.metrics:
            return {"message": "No metrics recorded"}
        
        total_operations = len(self.metrics)
        successful_operations = sum(1 for m in self.metrics if m.success)
        failed_operations = total_operations - successful_operations
        
        total_duration = sum(m.duration for m in self.metrics)
        avg_duration = total_duration / total_operations
        max_duration = max(m.duration for m in self.metrics)
        
        total_memory = sum(m.memory_usage for m in self.metrics)
        avg_memory = total_memory / total_operations
        max_memory = max(m.peak_memory for m in self.metrics)
        
        return {
            "total_operations": total_operations,
            "successful_operations": successful_operations,
            "failed_operations": failed_operations,
            "success_rate": successful_operations / total_operations,
            "total_duration": total_duration,
            "average_duration": avg_duration,
            "max_duration": max_duration,
            "total_memory_usage": total_memory,
            "average_memory_usage": avg_memory,
            "peak_memory_usage": max_memory
        }
    
    def export_metrics(self, filepath: str) -> None:
        """Export metrics to JSON file"""
        metrics_data = [asdict(metric) for metric in self.metrics]
        
        # Convert datetime objects to strings
        for metric in metrics_data:
            metric['timestamp'] = metric['timestamp'].isoformat()
        
        with open(filepath, 'w') as f:
            json.dump(metrics_data, f, indent=2)

class SystemMonitor:
    """System resource monitoring"""
    
    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.metrics: List[SystemMetrics] = []
        self.monitoring = False
        self.monitor_thread = None
        self.logger = logging.getLogger("SystemMonitor")
    
    def start_monitoring(self) -> None:
        """Start system monitoring"""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
        self.logger.info("System monitoring started")
    
    def stop_monitoring(self) -> None:
        """Stop system monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        
        self.logger.info("System monitoring stopped")
    
    def _monitor_loop(self) -> None:
        """Main monitoring loop"""
        while self.monitoring:
            try:
                metrics = self._collect_system_metrics()
                self.metrics.append(metrics)
                
                # Keep only last 1000 measurements
                if len(self.metrics) > 1000:
                    self.metrics = self.metrics[-1000:]
                
                time.sleep(self.interval)
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(self.interval)
    
    def _collect_system_metrics(self) -> SystemMetrics:
        """Collect current system metrics"""
        cpu_percent = psutil.cpu_percent()
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        return SystemMetrics(
            timestamp=datetime.now(),
            cpu_percent=cpu_percent,
            memory_percent=memory.percent,
            disk_usage=disk.percent,
            available_memory=memory.available / 1024 / 1024 / 1024,  # GB
            total_memory=memory.total / 1024 / 1024 / 1024,  # GB
            process_count=len(psutil.pids())
        )
    
    def get_current_metrics(self) -> SystemMetrics:
        """Get current system metrics"""
        return self._collect_system_metrics()
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of system metrics"""
        if not self.metrics:
            return {"message": "No metrics recorded"}
        
        avg_cpu = sum(m.cpu_percent for m in self.metrics) / len(self.metrics)
        avg_memory = sum(m.memory_percent for m in self.metrics) / len(self.metrics)
        max_cpu = max(m.cpu_percent for m in self.metrics)
        max_memory = max(m.memory_percent for m in self.metrics)
        
        return {
            "monitoring_duration": len(self.metrics) * self.interval,
            "average_cpu_usage": avg_cpu,
            "average_memory_usage": avg_memory,
            "peak_cpu_usage": max_cpu,
            "peak_memory_usage": max_memory,
            "current_cpu": self.metrics[-1].cpu_percent if self.metrics else 0,
            "current_memory": self.metrics[-1].memory_percent if self.metrics else 0
        }

class ErrorTracker:
    """Advanced error tracking and reporting"""
    
    def __init__(self, log_file: str = "errors.log"):
        self.log_file = log_file
        self.errors: List[Dict[str, Any]] = []
        self.logger = logging.getLogger("ErrorTracker")
        
        # Setup file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.ERROR)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def track_error(self, error: Exception, context: Dict[str, Any] = None) -> None:
        """Track an error with context"""
        error_info = {
            "timestamp": datetime.now().isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
            "context": context or {},
            "system_info": {
                "python_version": sys.version,
                "platform": sys.platform,
                "memory_usage": psutil.Process().memory_info().rss / 1024 / 1024
            }
        }
        
        self.errors.append(error_info)
        
        self.logger.error(
            f"Error tracked: {error_info['error_type']} - {error_info['error_message']}"
        )
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of tracked errors"""
        if not self.errors:
            return {"message": "No errors tracked"}
        
        error_types = {}
        for error in self.errors:
            error_type = error["error_type"]
            error_types[error_type] = error_types.get(error_type, 0) + 1
        
        return {
            "total_errors": len(self.errors),
            "error_types": error_types,
            "recent_errors": self.errors[-5:]  # Last 5 errors
        }

def profile_function(operation_name: str = None, metadata: Dict[str, Any] = None):
    """Decorator for profiling functions"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            profiler = PerformanceProfiler()
            op_name = operation_name or f"{func.__module__}.{func.__name__}"
            
            with profiler.profile_operation(op_name, metadata):
                return func(*args, **kwargs)
        
        return wrapper
    return decorator

def monitor_memory(threshold_mb: float = 1000):
    """Decorator for memory monitoring"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            process = psutil.Process()
            start_memory = process.memory_info().rss / 1024 / 1024
            
            result = func(*args, **kwargs)
            
            end_memory = process.memory_info().rss / 1024 / 1024
            memory_used = end_memory - start_memory
            
            if memory_used > threshold_mb:
                logging.warning(
                    f"Function {func.__name__} used {memory_used:.2f}MB of memory "
                    f"(threshold: {threshold_mb}MB)"
                )
            
            return result
        return wrapper
    return decorator

class MLAgentMonitor:
    """Main monitoring coordinator"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.profiler = PerformanceProfiler()
        self.system_monitor = SystemMonitor()
        self.error_tracker = ErrorTracker()
        self.logger = logging.getLogger("MLAgentMonitor")
        
        # Start system monitoring
        self.system_monitor.start_monitoring()
    
    def start_operation(self, operation: str, metadata: Dict[str, Any] = None) -> None:
        """Start monitoring an operation"""
        self.profiler.start_profiling(operation)
        self.logger.info(f"Started monitoring operation: {operation}")
    
    def end_operation(self, success: bool = True, error: Exception = None, 
                     metadata: Dict[str, Any] = None) -> PerformanceMetrics:
        """End monitoring an operation"""
        error_message = str(error) if error else None
        metrics = self.profiler.end_profiling(success, error_message, metadata)
        
        if error:
            self.error_tracker.track_error(error, metadata)
        
        return metrics
    
    def get_comprehensive_report(self) -> Dict[str, Any]:
        """Get comprehensive monitoring report"""
        return {
            "performance": self.profiler.get_metrics_summary(),
            "system": self.system_monitor.get_metrics_summary(),
            "errors": self.error_tracker.get_error_summary(),
            "timestamp": datetime.now().isoformat()
        }
    
    def export_all_metrics(self, output_dir: str) -> None:
        """Export all metrics to files"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Export performance metrics
        self.profiler.export_metrics(str(output_path / "performance_metrics.json"))
        
        # Export system metrics
        system_data = [asdict(metric) for metric in self.system_monitor.metrics]
        for metric in system_data:
            metric['timestamp'] = metric['timestamp'].isoformat()
        
        with open(output_path / "system_metrics.json", 'w') as f:
            json.dump(system_data, f, indent=2)
        
        # Export error data
        with open(output_path / "error_log.json", 'w') as f:
            json.dump(self.error_tracker.errors, f, indent=2)
        
        self.logger.info(f"All metrics exported to {output_dir}")
    
    def cleanup(self) -> None:
        """Cleanup monitoring resources"""
        self.system_monitor.stop_monitoring()
        self.logger.info("Monitoring cleanup completed")

# Global monitoring instance
ml_agent_monitor = MLAgentMonitor()

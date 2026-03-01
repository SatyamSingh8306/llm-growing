"""
Metrics tracking for the Growing LLM system.
Tracks training, validation, growth-specific, and scaling analysis metrics.
"""

import json
import logging
import os
import time
import torch
from typing import Dict, Any, Optional, List
from collections import defaultdict

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Comprehensive metrics tracking for growing LLM experiments."""

    def __init__(
        self,
        output_dir: str = "./output",
        log_file: Optional[str] = None,
        json_file: Optional[str] = None
    ):
        """
        Initialize metrics tracker.

        Args:
            output_dir: Directory to save metrics
            log_file: Optional log file name
            json_file: Optional JSON file for structured metrics
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Initialize metrics storage
        self.metrics: Dict[str, List[float]] = defaultdict(list)
        self.metadata: Dict[str, Any] = {}
        self.growth_events: List[Dict[str, Any]] = []
        self.scaling_data: List[Dict[str, Any]] = []

        # Timing
        self.start_time = time.time()
        self.step_times: List[float] = []

        # Current state
        self.current_step = 0
        self.current_epoch = 0
        self.current_growth_count = 0

        # File paths
        self.log_file = os.path.join(output_dir, log_file or "metrics.log")
        self.json_file = os.path.join(output_dir, json_file or "metrics.json")

        # Setup logging to file
        self._setup_file_logger()

    def _setup_file_logger(self):
        """Setup file handler for metrics logging."""
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)

    def record(self, name: str, value: float, step: Optional[int] = None):
        """
        Record a metric value.

        Args:
            name: Metric name
            value: Metric value
            step: Current step (uses current_step if not provided)
        """
        if step is None:
            step = self.current_step

        # Convert tensor to float if needed
        if hasattr(value, 'item'):
            value = value.item()

        self.metrics[name].append({"step": step, "value": float(value)})
        logger.info(f"Step {step} | {name}: {float(value):.6f}")

    def record_training(self, loss: float, perplexity: float, learning_rate: float):
        """
        Record training metrics.

        Args:
            loss: Training loss
            perplexity: Training perplexity
            learning_rate: Current learning rate
        """
        self.record("train/loss", loss)
        self.record("train/perplexity", perplexity)
        self.record("train/learning_rate", learning_rate)

    def record_validation(self, loss: float, perplexity: float):
        """
        Record validation metrics.

        Args:
            loss: Validation loss
            perplexity: Validation perplexity
        """
        self.record("val/loss", loss)
        self.record("val/perplexity", perplexity)

    def record_growth(
        self,
        growth_info: Dict[str, Any],
        val_loss_before: float,
        val_loss_after: float
    ):
        """
        Record growth event metrics.

        Args:
            growth_info: Information about the growth event
            val_loss_before: Validation loss before growth
            val_loss_after: Validation loss after growth
        """
        self.current_growth_count += 1

        event = {
            "growth_count": self.current_growth_count,
            "step": self.current_step,
            "old_num_layers": growth_info.get("old_num_layers"),
            "new_num_layers": growth_info.get("new_num_layers"),
            "old_params": growth_info.get("old_params"),
            "new_params": growth_info.get("new_params"),
            "params_added": growth_info.get("params_added"),
            "val_loss_before": val_loss_before,
            "val_loss_after": val_loss_after,
            "val_loss_delta": val_loss_after - val_loss_before,
            "timestamp": time.time() - self.start_time
        }

        self.growth_events.append(event)

        # Record individual metrics
        self.record("growth/count", self.current_growth_count)
        self.record("growth/params", growth_info.get("new_params", 0))
        self.record("growth/val_loss_delta", event["val_loss_delta"])

        logger.info(f"Growth #{self.current_growth_count}: {growth_info.get('new_num_layers')} layers, "
                    f"{growth_info.get('new_params'):,} params, val loss delta: {event['val_loss_delta']:.6f}")

    def record_scaling_analysis(
        self,
        num_params: int,
        train_loss: float,
        val_loss: float,
        train_perplexity: float,
        val_perplexity: float
    ):
        """
        Record scaling analysis data.

        Args:
            num_params: Total number of parameters
            train_loss: Training loss
            val_loss: Validation loss
            train_perplexity: Training perplexity
            val_perplexity: Validation perplexity
        """
        data = {
            "step": self.current_step,
            "num_params": num_params,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_perplexity": train_perplexity,
            "val_perplexity": val_perplexity,
            "growth_count": self.current_growth_count
        }

        self.scaling_data.append(data)
        self.record("scaling/params", num_params)

    def step(self):
        """Increment step counter."""
        self.current_step += 1

    def epoch(self):
        """Increment epoch counter."""
        self.current_epoch += 1

    def get_latest(self, name: str) -> Optional[float]:
        """Get the latest value for a metric."""
        if name in self.metrics and len(self.metrics[name]) > 0:
            return self.metrics[name][-1]["value"]
        return None

    def get_best(self, name: str, mode: str = "min") -> Optional[float]:
        """
        Get the best value for a metric.

        Args:
            name: Metric name
            mode: "min" or "max"

        Returns:
            Best value or None
        """
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return None

        values = [m["value"] for m in self.metrics[name]]
        if mode == "min":
            return min(values)
        return max(values)

    def get_history(self, name: str) -> List[Dict[str, float]]:
        """Get full history for a metric."""
        return self.metrics.get(name, [])

    def save_json(self):
        """Save metrics to JSON file."""
        # Convert metrics to JSON-serializable format
        def convert_to_json_serializable(obj):
            """Convert tensors and other objects to JSON-serializable format."""
            if isinstance(obj, torch.Tensor):
                return obj.item() if obj.numel() == 1 else obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_json_serializable(item) for item in obj]
            elif isinstance(obj, (int, float, str, bool, type(None))):
                return obj
            else:
                return str(obj)

        # Convert metrics
        metrics_json = {}
        for key, values in self.metrics.items():
            metrics_json[key] = convert_to_json_serializable(values)

        # Convert growth events
        growth_events_json = convert_to_json_serializable(self.growth_events)

        # Convert scaling data
        scaling_data_json = convert_to_json_serializable(self.scaling_data)

        data = {
            "metadata": self.metadata,
            "metrics": metrics_json,
            "growth_events": growth_events_json,
            "scaling_data": scaling_data_json,
            "summary": convert_to_json_serializable(self._compute_summary())
        }

        with open(self.json_file, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved metrics to {self.json_file}")

    def _compute_summary(self) -> Dict[str, Any]:
        """Compute summary statistics."""
        summary = {
            "total_steps": self.current_step,
            "total_epochs": self.current_epoch,
            "total_growths": self.current_growth_count,
            "total_time": time.time() - self.start_time,
            "best_val_loss": self.get_best("val/loss", mode="min"),
            "best_val_perplexity": self.get_best("val/perplexity", mode="min"),
        }

        # Add initial and final metrics
        if "val/loss" in self.metrics and len(self.metrics["val/loss"]) > 0:
            summary["initial_val_loss"] = self.metrics["val/loss"][0]["value"]
            summary["final_val_loss"] = self.metrics["val/loss"][-1]["value"]

        if "train/loss" in self.metrics and len(self.metrics["train/loss"]) > 0:
            summary["initial_train_loss"] = self.metrics["train/loss"][0]["value"]
            summary["final_train_loss"] = self.metrics["train/loss"][-1]["value"]

        # Growth summary
        if len(self.growth_events) > 0:
            summary["params_growth"] = {
                "initial": self.growth_events[0]["old_params"],
                "final": self.growth_events[-1]["new_params"],
                "multiplier": self.growth_events[-1]["new_params"] / max(self.growth_events[0]["old_params"], 1)
            }

        return summary

    def log_summary(self):
        """Log summary to console and file."""
        summary = self._compute_summary()

        logger.info("=" * 50)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Total steps: {summary.get('total_steps', 0)}")
        logger.info(f"Total epochs: {summary.get('total_epochs', 0)}")
        logger.info(f"Total growths: {summary.get('total_growths', 0)}")
        logger.info(f"Total time: {summary.get('total_time', 0):.2f}s")
        logger.info(f"Best val loss: {summary.get('best_val_loss', 'N/A'):.4f}")
        logger.info(f"Best val perplexity: {summary.get('best_val_perplexity', 'N/A'):.4f}")

        if "initial_val_loss" in summary:
            logger.info(f"Val loss: {summary['initial_val_loss']:.4f} -> {summary['final_val_loss']:.4f}")

        if "params_growth" in summary:
            pg = summary["params_growth"]
            logger.info(f"Params: {pg['initial']:,} -> {pg['final']:,} ({pg['multiplier']:.2f}x)")
        logger.info("=" * 50)


def log_metrics(metrics_dict: Dict[str, float], step: int, prefix: str = ""):
    """
    Log metrics dictionary.

    Args:
        metrics_dict: Dictionary of metric name -> value
        step: Current step
        prefix: Optional prefix for metric names
    """
    for name, value in metrics_dict.items():
        full_name = f"{prefix}/{name}" if prefix else name
        logger.info(f"Step {step} | {full_name}: {value:.6f}")

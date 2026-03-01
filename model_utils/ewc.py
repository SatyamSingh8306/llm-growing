"""
Elastic Weight Consolidation (EWC) regularization for the Growing LLM system.
Helps prevent catastrophic forgetting by penalizing changes to important parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)


class EWC:
    """
    Elastic Weight Consolidation (EWC) for preventing catastrophic forgetting.

    EWC adds a regularization term that penalizes changes to parameters that were
    important for previous tasks. Importance is measured using the Fisher Information
    matrix diagonal.
    """

    def __init__(
        self,
        model: nn.Module,
        ewc_lambda: float = 1000.0,
        device: str = "cuda"
    ):
        """
        Initialize EWC.

        Args:
            model: The model to apply EWC to
            ewc_lambda: Strength of EWC regularization
            device: Device to use
        """
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.device = device

        # Store optimal parameters after training on previous tasks
        self.opt_params: Dict[str, torch.Tensor] = {}
        # Store Fisher Information diagonal
        self.fisher: Dict[str, torch.Tensor] = {}
        # Whether EWC has been initialized
        self.initialized = False

    def compute_fisher(
        self,
        dataloader: torch.utils.data.DataLoader,
        num_samples: int = 1000
    ):
        """
        Compute Fisher Information matrix diagonal for current model parameters.

        Fisher is computed as the expected gradient squared of the log-likelihood
        with respect to each parameter.

        Args:
            dataloader: DataLoader for computing Fisher
            num_samples: Maximum number of samples to use
        """
        self.model.eval()

        # Initialize Fisher with zeros
        fisher_accum = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                fisher_accum[name] = torch.zeros_like(param.data)

        # Compute gradients for a subset of data
        sample_count = 0
        for batch in dataloader:
            if sample_count >= num_samples:
                break

            # Get input and labels
            if isinstance(batch, dict):
                input_ids = batch.get("input_ids")
                attention_mask = batch.get("attention_mask")
                labels = batch.get("labels", input_ids)
            else:
                input_ids, labels = batch

            if input_ids is None:
                continue

            # Move to device
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            # Forward pass
            self.model.zero_grad()
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

            # Compute log-likelihood for each token
            logits = outputs.logits
            log_probs = F.log_softmax(logits, dim=-1)

            # Get the log probability for the target tokens
            # Shift for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Compute loss for each position
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none"
            )

            # Backward pass
            loss.mean().backward()

            # Accumulate gradient squared
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher_accum[name] += param.grad.data ** 2

            sample_count += input_ids.size(0)

        # Average Fisher
        num_batches = min(num_samples, sample_count)
        for name in fisher_accum:
            self.fisher[name] = fisher_accum[name] / num_batches

        logger.info(f"Computed Fisher Information for {len(self.fisher)} parameter groups")

    def register_task(self, dataloader: Optional[torch.utils.data.DataLoader] = None):
        """
        Register current parameters as optimal for the previous task.

        If dataloader is provided, also compute Fisher Information.

        Args:
            dataloader: Optional dataloader for Fisher computation
        """
        # Store current parameters as optimal
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.opt_params[name] = param.data.clone()

        # Compute Fisher if dataloader provided
        if dataloader is not None:
            self.compute_fisher(dataloader)

        self.initialized = True
        logger.info("Registered task parameters for EWC")

    def penalty(self) -> torch.Tensor:
        """
        Compute EWC penalty (sum of (param - optimal_param)^2 * Fisher).

        Returns:
            EWC penalty value
        """
        if not self.initialized:
            return torch.tensor(0.0, device=self.device)

        penalty = torch.tensor(0.0, device=self.device)

        for name, param in self.model.named_parameters():
            if name in self.fisher and name in self.opt_params:
                # EWC penalty: Fisher * (param - optimal)^2
                diff = param - self.opt_params[name]
                penalty += (self.fisher[name] * diff ** 2).sum()

        return self.ewc_lambda * penalty

    def compute_ewc_loss(
        self,
        task_loss: torch.Tensor,
        use_penalty: bool = True
    ) -> torch.Tensor:
        """
        Compute combined loss with EWC regularization.

        Args:
            task_loss: Main task loss
            use_penalty: Whether to add EWC penalty

        Returns:
            Combined loss
        """
        if not use_penalty or not self.initialized:
            return task_loss

        ewc_penalty = self.penalty()
        return task_loss + ewc_penalty

    def save(self, path: str):
        """
        Save EWC state.

        Args:
            path: Path to save state
        """
        torch.save({
            "opt_params": self.opt_params,
            "fisher": self.fisher,
            "ewc_lambda": self.ewc_lambda,
            "initialized": self.initialized
        }, path)
        logger.info(f"Saved EWC state to {path}")

    def load(self, path: str):
        """
        Load EWC state.

        Args:
            path: Path to load state from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.opt_params = checkpoint["opt_params"]
        self.fisher = checkpoint["fisher"]
        self.ewc_lambda = checkpoint["ewc_lambda"]
        self.initialized = checkpoint["initialized"]
        logger.info(f"Loaded EWC state from {path}")


class OnlineEWC(EWC):
    """
    Online EWC variant that accumulates Fisher Information over multiple tasks.
    More memory efficient than standard EWC for multiple tasks.
    """

    def __init__(
        self,
        model: nn.Module,
        ewc_lambda: float = 1000.0,
        gamma: float = 0.95,
        device: str = "cuda"
    ):
        """
        Initialize Online EWC.

        Args:
            model: The model to apply EWC to
            ewc_lambda: Strength of EWC regularization
            gamma: Decay factor for previous Fisher Information
            device: Device to use
        """
        super().__init__(model, ewc_lambda, device)
        self.gamma = gamma

    def register_task(self, dataloader: Optional[torch.utils.data.DataLoader] = None):
        """
        Register task with online EWC update.

        For online EWC, we decay the old Fisher Information and add new Fisher.

        Args:
            dataloader: Optional dataloader for Fisher computation
        """
        if not self.initialized:
            # First task: just register
            super().register_task(dataloader)
            return

        # Decay old Fisher Information
        for name in self.fisher:
            self.fisher[name] = self.gamma * self.fisher[name]

        # Compute and add new Fisher
        if dataloader is not None:
            # Store current params
            temp_opt = {}
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    temp_opt[name] = param.data.clone()

            # Compute new Fisher
            self.compute_fisher(dataloader)

            # Add to existing Fisher
            for name in self.fisher:
                self.fisher[name] = self.fisher[name] + temp_opt.get(name, torch.zeros_like(self.fisher[name]))

            # Restore current params
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in temp_opt:
                    param.data = temp_opt[name]

        # Update optimal params
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.opt_params[name] = param.data.clone()

        logger.info("Registered task with online EWC")


def create_ewc(
    model: nn.Module,
    use_online: bool = False,
    ewc_lambda: float = 1000.0,
    device: str = "cuda",
    **kwargs
) -> EWC:
    """
    Factory function to create EWC module.

    Args:
        model: The model to apply EWC to
        use_online: Whether to use online EWC
        ewc_lambda: EWC regularization strength
        device: Device to use
        **kwargs: Additional arguments

    Returns:
        EWC module
    """
    if use_online:
        return OnlineEWC(
            model=model,
            ewc_lambda=ewc_lambda,
            device=device,
            **kwargs
        )
    return EWC(
        model=model,
        ewc_lambda=ewc_lambda,
        device=device
    )

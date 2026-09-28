"""
Data loading utilities for the Growing LLM system.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from typing import Optional, Dict, Any, List
import logging

from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """Simple text dataset for language modeling."""

    def __init__(
        self,
        texts: List[str],
        tokenizer: Any,
        max_length: int = 128,
        overlap: int = 0
    ):
        """
        Initialize text dataset.

        Args:
            texts: List of text strings
            tokenizer: Tokenizer
            max_length: Maximum sequence length
            overlap: Overlap between sequences
        """
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlap = overlap

        # Tokenize all texts
        self.encodings = []
        for text in texts:
            tokens = tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt"
            )
            self.encodings.append({
                "input_ids": tokens["input_ids"].squeeze(0),
                "attention_mask": tokens["attention_mask"].squeeze(0)
            })

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.encodings[idx]
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": encoding["input_ids"].clone()
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 2,
    drop_last: bool = False
) -> DataLoader:
    """
    Create a DataLoader.

    Args:
        dataset: Dataset
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of workers
        drop_last: Whether to drop last incomplete batch

    Returns:
        DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last
    )


def load_wikitext(
    tokenizer_name: str = "gpt2",
    max_length: int = 128,
    split: str = "train",
    dataset_config: str = "wikitext-2-raw-v1"
) -> Dataset:
    """
    Load WikiText dataset.

    Args:
        tokenizer_name: Tokenizer name
        max_length: Maximum sequence length
        split: Dataset split
        dataset_config: Dataset config

    Returns:
        Dataset
    """
    from datasets import load_dataset

    logger.info(f"Loading WikiText ({split})...")

    # Load dataset
    dataset = load_dataset(
        "wikitext",
        dataset_config,
        split=split
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Extract text
    texts = [example["text"] for example in dataset if example["text"].strip()]

    logger.info(f"Loaded {len(texts)} text examples")

    return TextDataset(texts, tokenizer, max_length)


def load_c4(
    tokenizer_name: str = "gpt2",
    max_length: int = 128,
    split: str = "train",
    dataset_config: str = "en",
    sample_size: Optional[int] = None
) -> Dataset:
    """
    Load C4 (Colossal Clean Crawled Corpus) dataset.
    Much larger and cleaner than WikiText.

    Args:
        tokenizer_name: Tokenizer name
        max_length: Maximum sequence length
        split: Dataset split
        dataset_config: Language config (e.g., "en", "en.noblocklist")
        sample_size: Optional limit on number of examples

    Returns:
        Dataset
    """
    from datasets import load_dataset

    logger.info(f"Loading C4 ({dataset_config}, {split})...")

    # Load dataset
    dataset = load_dataset(
        "c4",
        dataset_config,
        split=split,
        streaming=True  # Use streaming for large dataset
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Extract text
    texts = []
    for i, example in enumerate(dataset):
        if sample_size and i >= sample_size:
            break
        text = example["text"].strip()
        if text and len(text) > 50:  # Filter very short texts
            texts.append(text)

    logger.info(f"Loaded {len(texts)} text examples from C4")

    return TextDataset(texts, tokenizer, max_length)


def load_openwebtext(
    tokenizer_name: str = "gpt2",
    max_length: int = 128,
    split: str = "train",
    sample_size: Optional[int] = None
) -> Dataset:
    """
    Load OpenWebText dataset.
    Similar to GPT-2 training data.

    Args:
        tokenizer_name: Tokenizer name
        max_length: Maximum sequence length
        split: Dataset split
        sample_size: Optional limit on number of examples

    Returns:
        Dataset
    """
    from datasets import load_dataset

    logger.info(f"Loading OpenWebText ({split})...")

    # Load dataset
    dataset = load_dataset(
        "openwebtext",
        split=split,
        streaming=True
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Extract text
    texts = []
    for i, example in enumerate(dataset):
        if sample_size and i >= sample_size:
            break
        text = example["text"].strip()
        if text:
            texts.append(text)

    # Tokenize with proper padding
    tokenized = tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    return TextDataset(tokenized['input_ids'], tokenized['attention_mask'])


def load_pile(
    tokenizer_name: str = "gpt2",
    max_length: int = 128,
    split: str = "train",
    sample_size: Optional[int] = None
) -> Dataset:
    """
    Load The Pile dataset.
    Large diverse dataset for training.

    Args:
        tokenizer_name: Tokenizer name
        max_length: Maximum sequence length
        split: Dataset split
        sample_size: Optional limit on number of examples

    Returns:
        Dataset
    """
    from datasets import load_dataset

    logger.info(f"Loading The Pile ({split})...")

    # Load dataset. ``the_pile`` can raise DataFilesNotFoundError; try canonical
    # repo name first and fall back if necessary.
    try:
        dataset = load_dataset(
            "EleutherAI/pile",
            split=split,
            streaming=True
        )
    except Exception as e1:
        try:
            dataset = load_dataset(
                "the_pile",
                split=split,
                streaming=True
            )
        except Exception as e2:
            logger.error(f"Pile dataset load failed: {e1}\n{e2}")
            raise RuntimeError(
                "Cannot load The Pile dataset. Ensure the `datasets` package is installed "
                "and that you have access to the Hugging Face Hub, or pick a different dataset."
            )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Extract text
    texts = []
    for i, example in enumerate(dataset):
        if sample_size and i >= sample_size:
            break
        text = example["text"].strip()
        if text and len(text) > 50:
            texts.append(text)

    logger.info(f"Loaded {len(texts)} text examples from The Pile")

    return TextDataset(texts, tokenizer, max_length)


def create_dataloaders(
    dataset_name: str = "c4",
    tokenizer_name: str = "gpt2",
    max_length: int = 128,
    batch_size: int = 8,
    num_workers: int = 2,
    train_sample_size: int = 50000,
    val_sample_size: int = 5000
) -> Dict[str, DataLoader]:
    """
    Create train and validation dataloaders with better datasets.

    Args:
        dataset_name: Dataset name (c4, openwebtext, wikitext, pile)
        tokenizer_name: Tokenizer name
        max_length: Maximum sequence length
        batch_size: Batch size
        num_workers: Number of workers
        train_sample_size: Number of training examples (for streaming datasets)
        val_sample_size: Number of validation examples

    Returns:
        Dictionary with "train" and "val" dataloaders
    """
    dataset_name = dataset_name.lower()

    if dataset_name == "wikitext":
        return create_wikitext_dataloaders(tokenizer_name, max_length, batch_size, num_workers)

    from datasets import load_dataset

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    if dataset_name == "c4":
        logger.info("Loading C4 dataset...")
        # Try multiple approaches to load C4
        try:
            train_dataset = load_dataset(
                "c4", "en",
                split="train",
                streaming=True
            )
            val_dataset = load_dataset(
                "c4", "en",
                split="validation",
                streaming=True
            )

            train_texts = []
            for i, example in enumerate(train_dataset):
                if i >= train_sample_size:
                    break
                text = example["text"].strip()
                if text and len(text) > 50:
                    train_texts.append(text)

            val_texts = []
            for i, example in enumerate(val_dataset):
                if i >= val_sample_size:
                    break
                text = example["text"].strip()
                if text and len(text) > 50:
                    val_texts.append(text)

        except Exception as e:
            logger.warning(f"C4 loading failed: {e}")
            logger.info("Falling back to WikiText...")
            return create_wikitext_dataloaders(tokenizer_name, max_length, batch_size, num_workers)

    elif dataset_name == "openwebtext":
        logger.info("Loading OpenWebText dataset...")
        train_dataset = load_dataset("openwebtext", split="train", streaming=True)
        val_dataset = load_dataset("openwebtext", split="train", streaming=True)

        train_texts = []
        for i, example in enumerate(train_dataset):
            if i >= train_sample_size:
                break
            text = example["text"].strip()
            if text:
                train_texts.append(text)

        val_texts = []
        for i, example in enumerate(val_dataset):
            if i >= val_sample_size and i < val_sample_size + val_sample_size:
                text = example["text"].strip()
                if text:
                    val_texts.append(text)

    elif dataset_name == "pile":
        logger.info("Loading The Pile dataset...")
        # same recipe as load_pile() above
        try:
            train_dataset = load_dataset("EleutherAI/pile", split="train", streaming=True)
        except Exception as e1:
            try:
                train_dataset = load_dataset("the_pile", split="train", streaming=True)
            except Exception as e2:
                logger.error(f"Pile loading failed: {e1}\n{e2}")
                raise RuntimeError(
                    "Unable to fetch The Pile dataset. Ensure `datasets` is installed "
                    "and you have network access, or use a different dataset."
                )
        try:
            val_dataset = load_dataset("EleutherAI/pile", split="validation", streaming=True)
        except Exception:
            val_dataset = load_dataset("the_pile", split="validation", streaming=True)

        train_texts = []
        for i, example in enumerate(train_dataset):
            if i >= train_sample_size:
                break
            text = example["text"].strip()
            if text and len(text) > 50:
                train_texts.append(text)

        val_texts = []
        for i, example in enumerate(val_dataset):
            if i >= val_sample_size:
                break
            text = example["text"].strip()
            if text and len(text) > 50:
                val_texts.append(text)

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    logger.info(f"Loaded {len(train_texts)} train, {len(val_texts)} val examples")

    # Create datasets
    train_ds = TextDataset(train_texts, tokenizer, max_length)
    val_ds = TextDataset(val_texts, tokenizer, max_length)

    # Create dataloaders
    train_loader = create_dataloader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = create_dataloader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return {
        "train": train_loader,
        "val": val_loader
    }


def create_wikitext_dataloaders(
    tokenizer_name: str = "gpt2",
    max_length: int = 128,
    batch_size: int = 8,
    num_workers: int = 2,
    dataset_config: str = "wikitext-2-raw-v1"
) -> Dict[str, DataLoader]:
    """
    Create train and validation dataloaders for WikiText.

    Args:
        tokenizer_name: Tokenizer name
        max_length: Maximum sequence length
        batch_size: Batch size
        num_workers: Number of workers
        dataset_config: Dataset config

    Returns:
        Dictionary with "train" and "val" dataloaders
    """
    from datasets import load_dataset

    # Load datasets
    train_dataset = load_dataset(
        "wikitext",
        dataset_config,
        split="train"
    )

    val_dataset = load_dataset(
        "wikitext",
        dataset_config,
        split="validation"
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Extract text
    train_texts = [example["text"] for example in train_dataset if example["text"].strip()]
    val_texts = [example["text"] for example in val_dataset if example["text"].strip()]

    logger.info(f"Loaded {len(train_texts)} train, {len(val_texts)} val examples")

    # Create datasets
    train_ds = TextDataset(train_texts, tokenizer, max_length)
    val_ds = TextDataset(val_texts, tokenizer, max_length)

    # Create dataloaders
    train_loader = create_dataloader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = create_dataloader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return {
        "train": train_loader,
        "val": val_loader
    }

from datasets import load_dataset
from transformers import AutoTokenizer
import torch

def get_loaders(model_name="bert-base-uncased", max_len=128, batch_size=16):
    ds = load_dataset("go_emotions")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(examples):
        t = tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_len
        )
        t["labels"] = examples.get("labels", examples.get("label"))
        return t

    ds = ds.map(encode, batched=True)
    cols = ["input_ids", "attention_mask", "labels"]
    ds.set_format(type="torch", columns=cols)

    return (
        torch.utils.data.DataLoader(ds["train"], batch_size=batch_size, shuffle=True),
        torch.utils.data.DataLoader(ds["validation"], batch_size=batch_size),
        torch.utils.data.DataLoader(ds["test"], batch_size=batch_size)
    )

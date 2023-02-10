import os
import torch
import evaluate
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm
from config import TrainConfig
from data import get_loaders
from model import BertClassifier

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, leave=False):
        ids, mask, labels = (
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["labels"].to(device),
        )
        optimizer.zero_grad()
        logits = model(ids, mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def main():
    cfg = TrainConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, _ = get_loaders(cfg.model_name, cfg.max_len, cfg.batch_size)

    model = BertClassifier(cfg.model_name, num_labels=28).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=cfg.lr)
    accuracy = evaluate.load("accuracy")

    os.makedirs(cfg.out_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(cfg.epochs):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        model.eval()
        accuracy.reset()

        with torch.no_grad():
            for batch in val_loader:
                ids, mask, labels = (
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["labels"].to(device),
                )
                preds = model(ids, mask).argmax(-1).cpu()
                accuracy.add_batch(predictions=preds, references=labels.cpu())

        val_acc = accuracy.compute()["accuracy"]
        torch.save(model.state_dict(), f"{cfg.out_dir}/ckpt.pt")
        print(f"[Epoch {epoch}] Loss={loss:.4f}, Val_Acc={val_acc:.4f}")
        best_acc = max(best_acc, val_acc)

    print("Best Validation Accuracy:", best_acc)

if __name__ == "__main__":
    main()

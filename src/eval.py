import torch
from data import get_loaders
from model import BertClassifier
from config import TrainConfig

def main():
    cfg = TrainConfig()
    _, _, test_loader = get_loaders(cfg.model_name, cfg.max_len, cfg.batch_size)

    model = BertClassifier(cfg.model_name, num_labels=28)
    model.load_state_dict(torch.load("results/ckpt.pt", map_location="cpu"))
    model.eval()

    correct, total = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            preds = model(batch["input_ids"], batch["attention_mask"]).argmax(-1)
            correct += (preds == batch["labels"]).sum().item()
            total += len(preds)

    print("Test Accuracy:", correct / total)

if __name__ == "__main__":
    main()

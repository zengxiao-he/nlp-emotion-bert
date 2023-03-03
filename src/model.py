import torch
from torch import nn
from transformers import AutoModel

class BertClassifier(nn.Module):
    def __init__(self, model_name="bert-base-uncased", num_labels=28):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]  # [CLS] token
        return self.classifier(pooled)

# TODO: add dropout

import json
import pandas as pd
from torch.utils.data import Dataset

class SQCDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_len=50):
        self.df = pd.read_csv(csv_path)  # CSV با ستون‌های question, answer
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        question = self.df.iloc[idx]['question']
        answer = self.df.iloc[idx]['answer']
        # توکنایز کردن و برگرداندن tensorها
        # ...
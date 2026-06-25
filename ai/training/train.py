import sys
import os

# اضافه کردن مسیر ریشه پروژه به sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import json
from src.utils.helpers import setup_logger

# راه‌اندازی لاگر
logger = setup_logger("ModelTrainer")

# ==========================================
# 1. مدل ساده Transformer با Causal Mask (Decoder-only)
# ==========================================
class SimpleCausalLM(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.max_seq_len = max_seq_len

    def forward(self, x):
        """
        x: (batch, seq_len) - توکن‌های ورودی (شامل BOS و EOS)
        خروجی: (batch, seq_len, vocab_size) - logits برای هر موقعیت
        """
        seq_len = x.size(1)
        # embedding + positional encoding
        x_emb = self.embedding(x) + self.pos_encoding[:, :seq_len, :]
        # ماسک علی (causal mask) برای جلوگیری از دیدن آینده
        mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1).to(x.device)
        output = self.transformer(x_emb, mask=mask)
        logits = self.fc_out(output)
        return logits

# ==========================================
# 2. دیتاست سفارشی (پرسش و پاسخ)
# ==========================================
class SQCDataset(Dataset):
    def __init__(self, questions, answers, tokenizer, max_len=50):
        """
        questions: list of str
        answers: list of str
        tokenizer: دیکشنری نگاشت کلمه به اندیس (با کلیدهای <PAD>, <UNK>, <BOS>, <EOS>)
        max_len: حداکثر طول توالی
        """
        self.questions = questions
        self.answers = answers
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_idx = tokenizer.get("<PAD>", 0)
        self.bos_idx = tokenizer.get("<BOS>", 2)
        self.eos_idx = tokenizer.get("<EOS>", 3)
        self.unk_idx = tokenizer.get("<UNK>", 1)

    def __len__(self):
        return len(self.questions)

    def _tokenize(self, text):
        """تبدیل متن به لیست اندیس‌ها (توکنایز ساده بر اساس فاصله)"""
        tokens = text.lower().split()
        indices = [self.tokenizer.get(tok, self.unk_idx) for tok in tokens]
        return indices

    def __getitem__(self, idx):
        q = self.questions[idx]
        a = self.answers[idx]
        q_indices = self._tokenize(q)
        a_indices = self._tokenize(a)

        # اضافه کردن BOS و EOS
        q_indices = [self.bos_idx] + q_indices + [self.eos_idx]
        a_indices = [self.bos_idx] + a_indices + [self.eos_idx]

        # Padding یا برش به max_len
        if len(q_indices) > self.max_len:
            q_indices = q_indices[:self.max_len]
        else:
            q_indices += [self.pad_idx] * (self.max_len - len(q_indices))

        if len(a_indices) > self.max_len:
            a_indices = a_indices[:self.max_len]
        else:
            a_indices += [self.pad_idx] * (self.max_len - len(a_indices))

        return torch.tensor(q_indices, dtype=torch.long), torch.tensor(a_indices, dtype=torch.long)

def collate_fn(batch):
    """جمع‌آوری دسته‌ای از نمونه‌ها"""
    questions, answers = zip(*batch)
    return torch.stack(questions), torch.stack(answers)

# ==========================================
# 3. تابع آموزش
# ==========================================
def train_model(model, train_loader, optimizer, criterion, epochs, device='cpu'):
    model.train()
    model.to(device)
    logger.info(f"شروع آموزش برای {epochs} دوره روی دستگاه {device}")

    for epoch in range(epochs):
        total_loss = 0.0
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(device), targets.to(device)

            optimizer.zero_grad()
            output = model(data)  # خروجی: (batch, seq_len, vocab_size)
            loss = criterion(output.view(-1, output.size(-1)), targets.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if batch_idx % 10 == 0:
                logger.debug(f"Epoch {epoch+1:2d} | Batch {batch_idx:3d} | Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1}/{epochs} - Average Loss: {avg_loss:.4f}")

    return model

# ==========================================
# 4. تولید داده ساختگی (برای تست بدون دیتای واقعی)
# ==========================================
def create_dummy_data(num_samples=500, vocab_size=100, max_len=50):
    """تولید جفت‌های (پرسش، پاسخ) ساختگی"""
    questions = []
    answers = []
    for i in range(num_samples):
        questions.append(f"what is question {i}")
        answers.append(f"this is answer {i}")

    # ساخت توکنایزر ساده
    vocab = {f"tok_{j}": j for j in range(vocab_size)}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    vocab["<BOS>"] = 2
    vocab["<EOS>"] = 3
    return questions, answers, vocab

# ==========================================
# 5. اجرای اصلی (آموزش و ذخیره مدل)
# ==========================================
if __name__ == "__main__":
    # ایجاد پوشه مدل
    os.makedirs("ai/model", exist_ok=True)

    # بارگذاری تنظیمات از فایل config.json
    config_path = "ai/model/config.json"
    if not os.path.exists(config_path):
        logger.error("فایل config.json در مسیر ai/model یافت نشد. از مقادیر پیش‌فرض استفاده می‌شود.")
        config = {
            "vocab_size": 100,
            "d_model": 128,
            "nhead": 4,
            "num_layers": 2,
            "max_seq_len": 50,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 5
        }
    else:
        with open(config_path, "r") as f:
            config = json.load(f)

    logger.info(f"تنظیمات مدل: {config}")

    # ---------- آماده‌سازی داده ----------
    # در صورت داشتن دیتاست واقعی، این بخش را جایگزین کنید
    questions, answers, vocab = create_dummy_data(
        num_samples=500,
        vocab_size=config.get("vocab_size", 100),
        max_len=config.get("max_seq_len", 50)
    )

    dataset = SQCDataset(questions, answers, vocab, max_len=config.get("max_seq_len", 50))
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    # ---------- ساخت مدل ----------
    model = SimpleCausalLM(
        vocab_size=config.get("vocab_size", 100),
        d_model=config.get("d_model", 128),
        nhead=config.get("nhead", 4),
        num_layers=config.get("num_layers", 2),
        max_seq_len=config.get("max_seq_len", 50),
        dropout=config.get("dropout", 0.1)
    )

    # ---------- بهینه‌ساز و تابع هزینه ----------
    optimizer = optim.AdamW(model.parameters(), lr=config.get("learning_rate", 0.001), weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore padding index (0)

    # ---------- آموزش ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained_model = train_model(model, train_loader, optimizer, criterion,
                                epochs=config.get("epochs", 5), device=device)

    # ---------- ذخیره مدل ----------
    save_path = "ai/model/model.pt"
    torch.save(trained_model.state_dict(), save_path)
    logger.info(f"مدل با موفقیت در مسیر {save_path} ذخیره شد.")

    # ذخیره توکنایزر (برای استفاده در chat_engine)
    with open("ai/model/tokenizer.json", "w") as f:
        json.dump(vocab, f, indent=2)
    logger.info("توکنایزر در ai/model/tokenizer.json ذخیره شد.")
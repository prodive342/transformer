import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
import json
from collections import Counter
import string


def set_seed(seed: int = 42):
    """设置随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_training_curve(train_losses: list, val_losses: list, save_path: str):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()


class SimpleTokenizer:
    """简单的基于词汇表的tokenizer"""

    def __init__(self):
        self.vocab = {'<pad>': 0, '<unk>': 1, '<sos>': 2, '<eos>': 3}
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

    def fit_on_texts(self, texts, vocab_size=3000):  # 减小默认词汇表大小
        counter = Counter()
        for text in texts:
            # 简单的空格分割和清洗
            text = text.lower().strip()
            # 保留基本标点
            text = ''.join([ch for ch in text if ch.isalnum() or ch in ' .,!?\'"-'])
            tokens = text.split()
            counter.update(tokens)

        # 取前vocab_size个词
        for word, _ in counter.most_common(vocab_size - len(self.vocab)):
            if word and word not in self.vocab:
                idx = len(self.vocab)
                self.vocab[word] = idx
                self.reverse_vocab[idx] = word

    def encode(self, text, max_length=30):  # 减小默认序列长度
        text = text.lower().strip()
        text = ''.join([ch for ch in text if ch.isalnum() or ch in ' .,!?\'"-'])
        tokens = text.split()
        token_ids = [self.vocab.get(token, self.vocab['<unk>']) for token in tokens[:max_length - 2]]
        # 添加开始和结束标记
        token_ids = [self.vocab['<sos>']] + token_ids + [self.vocab['<eos>']]
        # 填充
        if len(token_ids) < max_length:
            token_ids.extend([self.vocab['<pad>']] * (max_length - len(token_ids)))
        else:
            token_ids = token_ids[:max_length]
        return torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        return len(self.vocab)


def load_jsonl_data(file_path):
    """加载JSONL格式的数据"""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
    except Exception as e:
        print(f"加载数据错误 {file_path}: {e}")
    return data
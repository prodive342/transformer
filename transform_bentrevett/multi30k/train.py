import torch
from torch.utils.data import Dataset, DataLoader
import os
import sys
import json

# 添加src目录到路径
sys.path.append('src')

from src.model import Transformer
from src.trainer import TransformerTrainer
from src.utils import set_seed, plot_training_curve, SimpleTokenizer, load_jsonl_data


class Multi30kDataset(Dataset):
    def __init__(self, file_path, max_length=30):
        self.data = load_jsonl_data(file_path)
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'en': item['en'],
            'de': item['de']
        }


def prepare_data():
    """准备本地multi30k数据集"""
    print("Loading dataset from local files...")

    # 先读取数据构建词汇表
    all_en_texts = []
    all_de_texts = []

    for file_path in ['data/multi30k/train.jsonl', 'data/multi30k/val.jsonl']:
        data = load_jsonl_data(file_path)
        for item in data:
            all_en_texts.append(item['en'])
            all_de_texts.append(item['de'])

    # 创建并训练tokenizer
    src_tokenizer = SimpleTokenizer()
    tgt_tokenizer = SimpleTokenizer()

    src_tokenizer.fit_on_texts(all_en_texts, vocab_size=3000)  # 减小词汇表大小
    tgt_tokenizer.fit_on_texts(all_de_texts, vocab_size=3000)

    def collate_fn(batch):
        src_texts = [item['en'] for item in batch]
        tgt_texts = [item['de'] for item in batch]

        # 使用tokenizer编码
        src_tokens = torch.stack([src_tokenizer.encode(text, max_length=30) for text in src_texts])  # 减小序列长度
        tgt_tokens = torch.stack([tgt_tokenizer.encode(text, max_length=30) for text in tgt_texts])

        return {
            'src': src_tokens,
            'tgt': tgt_tokens
        }

    # 创建数据集
    train_dataset = Multi30kDataset('data/multi30k/train.jsonl')
    val_dataset = Multi30kDataset('data/multi30k/val.jsonl')

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)  # 减小批次大小
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    # 获取词汇表大小
    src_vocab_size = len(src_tokenizer)
    tgt_vocab_size = len(tgt_tokenizer)

    return train_loader, val_loader, src_vocab_size, tgt_vocab_size, src_tokenizer, tgt_tokenizer


def main():
    # 设置随机种子
    set_seed(42)

    # 准备数据
    train_loader, val_loader, src_vocab_size, tgt_vocab_size, src_tokenizer, tgt_tokenizer = prepare_data()

    print(f"Source vocab size: {src_vocab_size}")
    print(f"Target vocab size: {tgt_vocab_size}")

    # 初始化模型（使用更小尺寸以适应CPU）
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=64,  # 进一步减小模型维度
        num_heads=4,
        num_layers=2,
        d_ff=128,  # 减小前馈网络维度
        max_seq_length=30,  # 减小序列长度
        dropout=0.1
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 初始化训练器
    trainer = TransformerTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        device='cpu'
    )

    # 开始训练
    print("Starting training...")
    trainer.train(epochs=30, save_path='best_model.pth')  # 减少训练轮数

    # 绘制训练曲线
    plot_training_curve(
        trainer.train_losses,
        trainer.val_losses,
        'training_curve.png'
    )

    # 保存tokenizer信息
    import pickle
    with open('src_tokenizer.pkl', 'wb') as f:
        pickle.dump(src_tokenizer.vocab, f)
    with open('tgt_tokenizer.pkl', 'wb') as f:
        pickle.dump(tgt_tokenizer.vocab, f)

    print("Training completed!")


if __name__ == "__main__":
    main()
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import time


class TransformerTrainer:
    def __init__(self, model, train_dataloader, val_dataloader, device='cpu'):
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device

        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
        self.optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)  # 降低学习率
        self.scheduler = StepLR(self.optimizer, step_size=5, gamma=0.8)  # 更频繁调整学习率

        self.train_losses = []
        self.val_losses = []

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        batch_count = 0

        for batch in tqdm(self.train_dataloader, desc="Training"):
            src, tgt = batch['src'].to(self.device), batch['tgt'].to(self.device)

            # 准备输入和输出 - 使用teacher forcing
            tgt_input = tgt[:, :-1]  # 去掉最后一个token
            tgt_output = tgt[:, 1:]  # 去掉第一个token

            # 跳过空批次
            if tgt_input.size(1) == 0:
                continue

            self.optimizer.zero_grad()

            try:
                # 前向传播
                output = self.model(src, tgt_input)

                # 计算损失
                loss = self.criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))

                # 反向传播
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)  # 减小梯度裁剪

                self.optimizer.step()

                total_loss += loss.item()
                batch_count += 1

            except RuntimeError as e:
                print(f"训练错误: {e}")
                continue

        return total_loss / batch_count if batch_count > 0 else float('inf')

    def validate(self):
        self.model.eval()
        total_loss = 0
        batch_count = 0

        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validation"):
                src, tgt = batch['src'].to(self.device), batch['tgt'].to(self.device)

                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]

                # 跳过空批次
                if tgt_input.size(1) == 0:
                    continue

                try:
                    output = self.model(src, tgt_input)
                    loss = self.criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))

                    total_loss += loss.item()
                    batch_count += 1
                except RuntimeError as e:
                    print(f"验证错误: {e}")
                    continue

        return total_loss / batch_count if batch_count > 0 else float('inf')

    def train(self, epochs=20, save_path='best_model.pth'):  # 减少epoch数
        best_val_loss = float('inf')

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            train_loss = self.train_epoch()
            val_loss = self.validate()

            self.scheduler.step()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'epoch': epoch
                }, save_path)
                print(f"Best model saved with val_loss: {val_loss:.4f}")
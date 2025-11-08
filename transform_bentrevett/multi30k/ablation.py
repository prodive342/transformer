import torch
import math
import matplotlib.pyplot as plt
from train import prepare_data
from model import Transformer
from trainer import TransformerTrainer
from utils import set_seed, plot_training_curve
import sys

sys.path.append('src')


def ablation_study_with_control():
    """控制良好的消融实验"""
    set_seed(42)  # 固定随机种子

    # 准备数据
    train_loader, val_loader, src_vocab_size, tgt_vocab_size, src_tokenizer, tgt_tokenizer = prepare_data()

    print("=" * 50)
    print("消融实验：位置编码的作用")
    print("=" * 50)

    # 实验1：完整模型（带位置编码） - 使用与train.py相同的参数
    print("\n1. 训练完整模型（带位置编码）...")
    model_with_pe = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=64,  # ✅ 与train.py保持一致
        num_heads=4,
        num_layers=2,
        d_ff=128,  # ✅ 与train.py保持一致
        max_seq_length=30,  # ✅ 与train.py保持一致
        dropout=0.1
    )

    trainer_with_pe = TransformerTrainer(
        model=model_with_pe,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        device='cpu'
    )

    trainer_with_pe.train(epochs=30, save_path='model_with_pe.pth')  # ✅ 与train.py保持一致

    # 实验2：无位置编码模型 - 使用与train.py相同的参数
    print("\n2. 训练无位置编码模型...")

    class TransformerNoPE(Transformer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # 彻底移除位置编码
            self.src_pos_encoding = None
            self.tgt_pos_encoding = None

        def encode(self, src):
            src_mask = self.create_src_mask(src)
            # 移除位置编码
            src_embedded = self.dropout(self.src_embedding(src) * math.sqrt(self.d_model))

            enc_output = src_embedded
            for layer in self.encoder_layers:
                enc_output = layer(enc_output, src_mask)

            return enc_output, src_mask

        def decode(self, tgt, enc_output, src_mask):
            tgt_mask = self.create_tgt_mask(tgt)
            # 移除位置编码
            tgt_embedded = self.dropout(self.tgt_embedding(tgt) * math.sqrt(self.d_model))

            dec_output = tgt_embedded
            for layer in self.decoder_layers:
                dec_output = layer(dec_output, enc_output, src_mask, tgt_mask)

            return dec_output

    model_no_pe = TransformerNoPE(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=64,  # ✅ 与train.py保持一致
        num_heads=4,
        num_layers=2,
        d_ff=128,  # ✅ 与train.py保持一致
        max_seq_length=30,  # ✅ 与train.py保持一致
        dropout=0.1
    )

    trainer_no_pe = TransformerTrainer(
        model=model_no_pe,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        device='cpu'
    )

    trainer_no_pe.train(epochs=30, save_path='model_no_pe.pth')  # ✅ 与train.py保持一致

    # 结果分析
    print("\n" + "=" * 50)
    print("消融实验结果分析")
    print("=" * 50)

    # 加载最佳检查点
    checkpoint_with_pe = torch.load('model_with_pe.pth', map_location='cpu')
    checkpoint_no_pe = torch.load('model_no_pe.pth', map_location='cpu')

    print(f"完整模型最佳验证损失: {checkpoint_with_pe['val_loss']:.4f}")
    print(f"无位置编码模型最佳验证损失: {checkpoint_no_pe['val_loss']:.4f}")

    # 计算相对性能
    if checkpoint_with_pe['val_loss'] < checkpoint_no_pe['val_loss']:
        improvement = ((checkpoint_no_pe['val_loss'] - checkpoint_with_pe['val_loss']) /
                       checkpoint_no_pe['val_loss']) * 100
        print(f"位置编码带来 {improvement:.2f}% 的性能提升")
    else:
        degradation = ((checkpoint_with_pe['val_loss'] - checkpoint_no_pe['val_loss']) /
                       checkpoint_no_pe['val_loss']) * 100
        print(f"移除位置编码导致 {degradation:.2f}% 的性能下降")

    # 绘制对比曲线
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    plt.plot(trainer_with_pe.train_losses, label='With PE - Train', linestyle='-')
    plt.plot(trainer_with_pe.val_losses, label='With PE - Val', linestyle='-')
    plt.plot(trainer_no_pe.train_losses, label='No PE - Train', linestyle='--')
    plt.plot(trainer_no_pe.val_losses, label='No PE - Val', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Curves: With vs Without Positional Encoding')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    # 只显示验证损失对比
    plt.plot(trainer_with_pe.val_losses, label='With Positional Encoding', linewidth=2)
    plt.plot(trainer_no_pe.val_losses, label='Without Positional Encoding', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title('Validation Loss Comparison')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('ablation_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    return trainer_with_pe, trainer_no_pe, src_tokenizer, tgt_tokenizer


def qualitative_analysis(trainer_with_pe, trainer_no_pe, src_tokenizer, tgt_tokenizer):
    """定性分析两种模型的翻译质量"""
    print("\n" + "=" * 50)
    print("定性分析")
    print("=" * 50)

    # 直接使用训练好的模型，避免加载问题
    model_with_pe = trainer_with_pe.model
    model_no_pe = trainer_no_pe.model

    model_with_pe.eval()
    model_no_pe.eval()

    # 创建反向词典
    src_reverse_vocab = {v: k for k, v in src_tokenizer.vocab.items()}
    tgt_reverse_vocab = {v: k for k, v in tgt_tokenizer.vocab.items()}

    test_sentences = [
        "A group of people are shopping at an outdoor market.",
        "Two dogs are running through the snow.",
        "A child is holding a stuffed bear.",
        "A man is playing guitar on stage.",
        "The sun is shining brightly in the sky."
    ]

    print("翻译质量对比:")
    print("-" * 80)

    for sentence in test_sentences:
        translation_with_pe = translate_sentence(
            model_with_pe, sentence, src_tokenizer.vocab, tgt_tokenizer.vocab,
            src_reverse_vocab, tgt_reverse_vocab
        )
        translation_no_pe = translate_sentence(
            model_no_pe, sentence, src_tokenizer.vocab, tgt_tokenizer.vocab,
            src_reverse_vocab, tgt_reverse_vocab
        )

        print(f"英文: {sentence}")
        print(f"带位置编码: {translation_with_pe}")
        print(f"无位置编码: {translation_no_pe}")
        print()


def translate_sentence(model, sentence, src_vocab, tgt_vocab, src_reverse_vocab, tgt_reverse_vocab, max_length=30):
    """翻译单个句子"""
    model.eval()

    import string

    # 简单的tokenization
    tokens = sentence.lower().translate(str.maketrans('', '', string.punctuation)).split()
    token_ids = [src_vocab.get(token, src_vocab['<unk>']) for token in tokens]
    token_ids = [src_vocab['<sos>']] + token_ids + [src_vocab['<eos>']]

    if len(token_ids) > max_length:
        token_ids = token_ids[:max_length]
    else:
        token_ids.extend([src_vocab['<pad>']] * (max_length - len(token_ids)))

    src_tensor = torch.tensor([token_ids])

    # 编码
    with torch.no_grad():
        enc_output, src_mask = model.encode(src_tensor)

    # 解码
    tgt_tensor = torch.tensor([[tgt_vocab['<sos>']] + [tgt_vocab['<pad>']] * (max_length - 1)])

    for i in range(1, max_length):
        with torch.no_grad():
            output = model(src_tensor, tgt_tensor[:, :i + 1])

        next_token = output[0, i].argmax().item()
        tgt_tensor[0, i] = next_token

        if next_token == tgt_vocab['<eos>']:
            break

    # 转换为文本
    translated_tokens = []
    for token_id in tgt_tensor[0].tolist():
        if token_id == tgt_vocab['<eos>']:
            break
        if token_id not in [tgt_vocab['<sos>'], tgt_vocab['<pad>']]:
            translated_tokens.append(tgt_reverse_vocab.get(token_id, '<unk>'))

    return ' '.join(translated_tokens)


if __name__ == "__main__":
    trainer_with_pe, trainer_no_pe, src_tokenizer, tgt_tokenizer = ablation_study_with_control()
    qualitative_analysis(trainer_with_pe, trainer_no_pe, src_tokenizer, tgt_tokenizer)
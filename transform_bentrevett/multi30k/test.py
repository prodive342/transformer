import torch
import json
import sys
import pickle

# 添加src目录到路径
sys.path.append('src')

from src.model import Transformer
from src.utils import set_seed, SimpleTokenizer


def load_model_and_tokenizers(model_path, src_vocab_size, tgt_vocab_size):
    """加载模型和tokenizer"""
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        max_seq_length=30,
        dropout=0.1
    )

    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 加载tokenizer
    try:
        with open('src_tokenizer.pkl', 'rb') as f:
            src_vocab = pickle.load(f)
        with open('tgt_tokenizer.pkl', 'rb') as f:
            tgt_vocab = pickle.load(f)

        # 创建反向词典
        src_reverse_vocab = {v: k for k, v in src_vocab.items()}
        tgt_reverse_vocab = {v: k for k, v in tgt_vocab.items()}

        return model, src_vocab, tgt_vocab, src_reverse_vocab, tgt_reverse_vocab
    except:
        print("Tokenizer files not found, using dummy tokenizers")
        return model, None, None, None, None


def translate_sentence(model, sentence, src_vocab, tgt_vocab, src_reverse_vocab, tgt_reverse_vocab, max_length=30):
    """翻译单个句子"""
    model.eval()

    # 简单的tokenization
    tokens = sentence.lower().split()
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


def test_model():
    """测试模型"""
    set_seed(42)

    # 加载tokenizer获取词汇表大小
    try:
        with open('src_tokenizer.pkl', 'rb') as f:
            src_vocab = pickle.load(f)
        with open('tgt_tokenizer.pkl', 'rb') as f:
            tgt_vocab = pickle.load(f)

        src_vocab_size = len(src_vocab)
        tgt_vocab_size = len(tgt_vocab)
    except:
        print("Cannot test without tokenizer files. Please run training first.")
        return

    model, src_vocab, tgt_vocab, src_reverse_vocab, tgt_reverse_vocab = load_model_and_tokenizers(
        'best_model.pth', src_vocab_size, tgt_vocab_size
    )

    if src_vocab is None:
        print("Cannot test without tokenizer files")
        return

    # 测试一些句子
    test_sentences = [
        "A group of people are shopping at an outdoor market.",
        "Two dogs are running through the snow.",
        "A child is holding a stuffed bear.",
        "A man is playing guitar on stage.",
        "People are walking in a park."
    ]

    print("Translation Examples:")
    print("-" * 30)

    for sentence in test_sentences:
        translation = translate_sentence(
            model, sentence, src_vocab, tgt_vocab, src_reverse_vocab, tgt_reverse_vocab
        )
        print(f"English: {sentence}")
        print(f"German:  {translation}")
        print()


if __name__ == "__main__":
    test_model()
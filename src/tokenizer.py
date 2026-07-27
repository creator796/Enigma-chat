class PerCharTokenizer:
    def __init__(self, text):
        # Добавляем специальный токен для неизвестных символов
        self.chars = sorted(list(set(text))) + ['<UNK>']
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.unk_idx = self.stoi['<UNK>']

    def encode(self, s):
        # Если символ не найден, заменяем на <UNK>
        return [self.stoi.get(c, self.unk_idx) for c in s]

    def decode(self, ids):
        # При декодировании <UNK> можно выводить как '?' или пробел
        return ''.join([self.itos.get(i, '?') for i in ids])
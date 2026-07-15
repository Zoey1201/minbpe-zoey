def __init__(self):
    self.merges = {}
    self.vocab = {}

def get_stats(ids, counts=None):
    counts = {} if counts is None else counts
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)      # 配上了: 放新编号
            i += 2                  # 跳过这一对
        else:
            newids.append(ids[i])   # 没配上: 原样放回
            i += 1                  # 正常走一格
    return newids

# -----------------------------------------------------------------------------
# the base Tokenizer class
class Tokenizer:

    def train(self, text, vocab_size):
        raise NotImplementedError    # 空壳: 子类必须自己实现
    def encode(self, text):
        raise NotImplementedError
    def decode(self, ids):
        raise NotImplementedError
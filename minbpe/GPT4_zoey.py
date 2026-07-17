import tiktoken
import regex as re
from .base_zoey import get_stats, merge
from .regex_zoey import RegexTokenizer

# GPT-4 的切分 pattern (和 GPT-2 略不同: 数字最多3位一块、大小写不敏感的缩写等)
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

def bpe(mergeable_ranks, token, max_rank):
    # token: 目标字节串, 如 b' the';  max_rank: 它自己的 rank
    # 返回: 合并到只剩 2 块时的那 2 块
    parts = [bytes([b]) for b in token]        # 拆回单字节: [b' ', b't', b'h', b'e']
    while len(parts) > 2:                       # TODO0: 想想为什么是 >2 不是 >=2
        # 找当前所有相邻对里 rank 最小的(且 rank < max_rank)
        min_idx, min_rank = None, None
        for i in range(len(parts) - 1):
            rank = mergeable_ranks.get(parts[i] + parts[i+1])   # bytes 相加=拼接
            # TODO1: 如果 rank 不是 None 且 小于 max_rank 且 (min_rank是None 或 rank更小)
            # -> 记下 min_idx=i, min_rank=rank
            if rank is not None and rank < max_rank and (min_rank is None or rank < min_rank):
                min_idx, min_rank = i, rank
        if min_rank is None:
            break                               # 没有可用规则了
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx+1]] + parts[min_idx+2:] # TODO2: 把 parts[min_idx] 和 parts[min_idx+1] 合并成一块
        #        parts = parts[:min_idx] + [两块拼接] + parts[min_idx+2:]
    return parts

def recover_merges(mergeable_ranks):
    merges = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue                      # 单字节是原子, 没有爹妈
        p0, p1 = bpe(mergeable_ranks, token, rank)     # 找爹妈(两个bytes)
        # 换算回"编号对 -> 编号": 爹妈的编号就是它们各自的 rank
        ix0, ix1 = mergeable_ranks[p0], mergeable_ranks[p1]
        merges[(ix0, ix1)] = rank
    return merges


class GPT4Tokenizer(RegexTokenizer):
    def __init__(self):
        super().__init__()  # 先跑父类的出厂设置(见下)
        self.pattern = re.compile(GPT4_SPLIT_PATTERN)          # 换成 GPT-4 的 pattern
        enc = tiktoken.get_encoding("cl100k_base")
        ranks = enc._mergeable_ranks
        self.merges = recover_merges(ranks)                     # 恢复的账本(要跑一分钟)
        self.vocab = {rank: token for token, rank in ranks.items()}   # 编号->真实字节
        self.byte_shuffle = {i: ranks[bytes([i])] for i in range(256)}  # 真实字节->GPT4编号

    def train(self, text, vocab_size):
        raise NotImplementedError("GPT4Tokenizer 不训练, 规则来自 tiktoken")

    def encode(self, text):
        chunks = re.findall(self.pattern, text)
        ids = []
        for ch in chunks:
            chunk_ids = [self.byte_shuffle[b] for b in ch.encode("utf-8")]   # ← 和父类唯一的区别
            while len(chunk_ids) >= 2:
                stats = get_stats(chunk_ids)
                pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                chunk_ids = merge(chunk_ids, pair, self.merges[pair])
            ids.extend(chunk_ids)
        return ids
    # decode 不用写! 继承父类的就对 —— 想想为什么(下面考你)
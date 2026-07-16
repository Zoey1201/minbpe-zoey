import regex as re
from .base_zoey import Tokenizer, get_stats, merge # type: ignore

GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class RegexTokenizer(Tokenizer):
    def __init__(self):
        super().__init__()
        self.pattern = re.compile(GPT2_SPLIT_PATTERN)

    def train(self, text, vocab_size):
        num_merges = vocab_size - 256
        chunks = re.findall(self.pattern, text)            # 先切块
        ids_list = [list(ch.encode("utf-8")) for ch in chunks]   # 每块各自转字节: list 的 list

        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}

        for i in range(num_merges):
            stats = {}
            for chunk_ids in ids_list:
                get_stats(chunk_ids, stats)        # TODO1: 每块都记到同一本账 stats 上
            if not stats:          # 没有可合并的对了, 提前收工
                break
            pair = max(stats, key=stats.get)       # TODO2: 全局最高频(和Basic一样)
            idx = 256 + i
            ids_list = [merge(chunk_ids, pair, idx) for chunk_ids in ids_list]   # TODO3
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]

        self.merges = merges
        self.vocab = vocab

    def encode(self, text):
        chunks = re.findall(self.pattern, text)  ##findall() 是 **Python 正则表达式（re 模块）**中，找到字符串中所有符合某个模式（pattern）的内容，并返回一个列表。
        ids = []
        for ch in chunks:
            chunk_ids = list(ch.encode("utf-8"))
            while len(chunk_ids) >= 2:
                stats = get_stats(chunk_ids)
                pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                chunk_ids = merge(chunk_ids, pair, self.merges[pair])
            ids.extend(chunk_ids)          # 注意是 extend 不是 append: 拼接进总列表
        return ids
    
    def decode(self, ids):  # 编号列表 -> 查 vocab 拼回字节 -> utf-8 解码
        parts = []
        for idx in ids:
            parts.append(self.vocab[idx])          # 查表
        text_bytes = b"".join(parts)               # 拼接: 空字节串当胶水
        return text_bytes.decode("utf-8", errors="replace")   # 翻译回文字
        # 重复: 统计最高频相邻对 -> 分配新编号 -> 全文替换






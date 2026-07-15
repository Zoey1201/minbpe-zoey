from .base_zoey import Tokenizer, get_stats, merge

class BasicTokenizer(Tokenizer):

    def __init__(self):
        super().__init__()
        self.merges = {}      # (int, int) -> int   合并规则: 哪对 -> 新编号
        self.vocab = {}       # int -> bytes        每个编号对应的字节串

    def train(self, text, vocab_size):
        num_merges = vocab_size - 256                  # 你算过的: 300-256=44
        ids = list(text.encode("utf-8"))               # 文本 -> 字节编号列表 (0~255)

        merges = {}                                    # (p0,p1) -> 新编号, encode 要用
        vocab = {idx: bytes([idx]) for idx in range(256)}   # 编号 -> 字节串, decode 要用

        for i in range(num_merges):
            stats = get_stats(ids)
            pair = max(stats, key=stats.get)
            idx = 256 + i                              # 新编号: 256, 257, 258...
            ids = merge(ids, pair, idx) 
            merges[pair] = idx                         # 记账: 这对 -> 这个编号
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]   # 新编号的字节串 = 两半拼接
            print(f"merge {i+1}: {pair} -> {idx}")     # 看着它学

        self.merges = merges
        self.vocab = vocab

    def encode(self, text):   # 文本 -> 字节 -> 按 merges 反复合并 -> 编号列表
        ids = list(text.encode("utf-8"))          # 文本 -> 字节编号
        while len(ids) >= 2:                       # 只剩 1 个编号就没有"相邻对"了
            stats = get_stats(ids)                 # 当前文本里有哪些相邻对
            # 在这些对里, 挑 merges 编号最小的:
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids

    def decode(self, ids):  # 编号列表 -> 查 vocab 拼回字节 -> utf-8 解码
        parts = []
        for idx in ids:
            parts.append(self.vocab[idx])          # 查表
        text_bytes = b"".join(parts)               # 拼接: 空字节串当胶水
        return text_bytes.decode("utf-8", errors="replace")   # 翻译回文字
        # 重复: 统计最高频相邻对 -> 分配新编号 -> 全文替换

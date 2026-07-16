# 终端: pip install tiktoken
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")        # GPT-4 的 tokenizer

# ① 目标长什么样: 这就是你最终要复刻的输出
#print(enc.encode("hello world!!!"))

# ② 它的"账本"长什么样
ranks = enc._mergeable_ranks                       # 下划线开头=内部数据, 我们要挖它
#print(len(ranks))                                  # 词表多大?
items = list(ranks.items())
#print(items[:5])                                   # 前几条: 单字节
#print(items[300:303])                              # 靠后几条: 合并出来的

#:让你的 RegexTokenizer 装上 GPT-4 的真实 merges,对同一段文本输出和 tiktoken(OpenAI 官方库)逐 token 一致。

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

#print(bpe(ranks, b'as', 300))     # 应得 [b'a', b's']
#print(bpe(ranks, b'ct', 302))      # 预期 [b'c', b't']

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

merges = recover_merges(ranks)
#print(len(merges))          # 应约 100000 (100256 减去 256 单字节和特殊)

enc = tiktoken.get_encoding("cl100k_base")
byte_shuffle = {i: ranks[bytes([i])] for i in range(256)}          # 真实字节值 -> GPT4编号
inverse_shuffle = {v: k for k, v in byte_shuffle.items()}          # 反查
print(byte_shuffle[33])     # '!' 的真实值33 -> 应打印 0 (你观察到的那条)
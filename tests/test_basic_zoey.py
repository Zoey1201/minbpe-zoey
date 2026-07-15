# test_basic_zoey.py
# 跑法: python test_basic_zoey.py
# 全部通过会打印 all tests passed; 任何一条失败会在那行 assert 报错停下

from minbpe.base_zoey import get_stats, merge
from minbpe.BasicTokenizer_zoey import BasicTokenizer

# ---------- 1) 工具函数单元测试 ----------

def test_get_stats():
    assert get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    assert get_stats([7]) == {}                    # 只有一个元素: 没有相邻对
    print("test_get_stats passed")

def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 256) == [256, 3, 256]
    assert merge([1, 2], (1, 2), 256) == [256]     # 整条就是一对
    assert merge([1, 2, 2], (2, 2), 256) == [1, 256]   # 对在末尾: 越界挡板要顶住
    assert merge([5, 6, 7], (1, 2), 256) == [5, 6, 7]  # 没有这对: 原样返回
    print("test_merge passed")

# ---------- 2) 维基百科 BPE 经典例子: 精确断言 ----------
# https://en.wikipedia.org/wiki/Byte_pair_encoding 的手算例子:
#   aaabdaaabac
#   merge 1: "aa"->256   =>  [256]abd[256]abac
#   merge 2: (256,'a')->257  =>  [257]bd[257]bac    (最高频对是 256+a)
#   merge 3: (257,'b')->258  =>  [258]d[258]ac
# 所以 encode 结果必须精确等于 [258, 100, 258, 97, 99]  (100='d', 97='a', 99='c')

def test_wikipedia_example():
    tok = BasicTokenizer()
    text = "aaabdaaabac"
    tok.train(text, 256 + 3)                      # 恰好 3 次合并
    ids = tok.encode(text)
    assert ids == [258, 100, 258, 97, 99], f"got {ids}"
    assert tok.decode(ids) == text                # 往返还原
    print("test_wikipedia_example passed")

# ---------- 3) 往返一致: decode(encode(s)) == s ----------

def test_roundtrip():
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3)
    cases = [
        "",                                        # 空串: encode 应返回 [] 且不报错
        "hello world!",
        "你好，世界",                                # 中文: 靠 256 字节兜底
        "🙂 emoji & symbols ©",
        "aaabdaaabac",
    ]
    for s in cases:
        assert tok.decode(tok.encode(s)) == s, f"roundtrip failed on: {s!r}"
    print("test_roundtrip passed")

# ---------- 4) train 的记账检查 ----------

def test_train_bookkeeping():
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3)
    assert len(tok.merges) == 3                    # 恰好学了 3 条规则
    assert len(tok.vocab) == 256 + 3               # 词表 = 256 原子 + 3 新编号
    assert tok.vocab[256] == b"aa"                 # 第一条合并的字节串
    print("test_train_bookkeeping passed")


if __name__ == "__main__":
    test_get_stats()
    test_merge()
    test_wikipedia_example()
    test_roundtrip()
    test_train_bookkeeping()
    print("\nall tests passed ✓")

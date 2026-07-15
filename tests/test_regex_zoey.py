from minbpe.regex_zoey import RegexTokenizer

tok = RegexTokenizer()
tok.train('dog. dog! dog?', 256 + 3)

# 1) 往返一致, 含中文
for s in ['dog. dog!', 'hello 你好!', '']:
    assert tok.decode(tok.encode(s)) == s, s

# 2) regex 专属: 标点以原始字节孤立出现
ids = tok.encode('dog. dog!')
print(ids)                    # 预期 [257, 46, 258, 33]
assert 46 in ids and 33 in ids

print('regex tests passed')
from minbpe.GPT4_zoey import GPT4Tokenizer

tok = GPT4Tokenizer()          # 初始化约一分钟(恢复merges), 正常
tok.register_special_tokens({'<|endoftext|>': 100257})
ids = tok.encode_special("hello<|endoftext|>world")
print(ids)
assert 100257 in ids
assert tok.decode(ids) == "hello<|endoftext|>world"
print("special token tests passed")
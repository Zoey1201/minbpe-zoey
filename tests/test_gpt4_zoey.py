import tiktoken
from minbpe.GPT4_zoey import GPT4Tokenizer

enc = tiktoken.get_encoding("cl100k_base")
tok = GPT4Tokenizer()          # 初始化要一分钟(在恢复10万条merges), 正常

for s in ["hello world!!!", "Zoey 在学 tokenizer, 2026!", "    indented\n\ncode"]:
    assert tok.encode(s) == enc.encode(s), s      # 和官方逐 token 一致
    assert tok.decode(tok.encode(s)) == s, s
print("gpt4 tests passed: 你的 tokenizer 和 tiktoken 输出一致 ✓")
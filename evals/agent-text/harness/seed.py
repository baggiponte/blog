# Plants the proofreading key's errors in a post: python3 -I seed.py <key.json> <index.md>
import json, sys
key = json.load(open(sys.argv[1]))
path = sys.argv[2]
text = open(path).read()
for e in key:
    assert text.count(e["good"]) == 1, ("good not unique", e["good"])
    text = text.replace(e["good"], e["bad"])
    assert text.count(e["bad"]) == 1, ("bad not unique", e["bad"])
open(path, "w").write(text)

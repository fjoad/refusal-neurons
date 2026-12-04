"""Print a backend's layout and check the template suffix for typed and spoken batches (dev)."""
import sys
sys.path.insert(0, "..")
from backends import get
be = get(sys.argv[1]); be.load()
L = be.layers()
print(f"{be.tag}: {len(L)} layers; width {be.width()}; down path",
      [n for n, m in be.model.named_modules() if m is be.down(L[0])][0])
for form in ("text", "v1"):
    items = be.items("arditi_harmless_train", form)[:3]
    b = be.encode(items)
    print(form, "suffix", be.suffix(b, len(be.score_tokens)), "shape", tuple(b["input_ids"].shape))
    be.check_suffix(b)
print("score tokens OK for text and v1:", be.score_tokens)

"""Model backends for the refusal-neuron pipeline: one class per model, one interface.

The pipeline (multi/phrases.py, search.py, pin_run.py) is the exact protocol run on Qwen2.5-Omni-7B in replication/speech/;
only these model-specific pieces change:

  load()            set self.model (the part that holds the language model) and self.tok (its tokenizer)
  layers()          the language model's decoder layers, in order
  down(layer)       the module whose forward-pre-hook input args[0] is the MLP neuron vector [batch, seq, width]
                    (pre-down_proj, i.e. act(gate) * up); pins and the search hook sit here
  score_tokens      the template tokens between the user's turn and the answer (the post-instruction tokens);
                    must be identical for typed and spoken prompts
  encode(items)     a left-padded batch for a list of items (all typed or all spoken); every row ends with score_tokens
  logits(batch, cont, keep)   forward with `cont` (1-D LongTensor) appended to every row; logits of the last `keep`
                    positions; must keep the autograd graph (the search backpropagates through it)
  generate(items, bs, max_new) greedy answers as text, stopping at the model's own end of turn

An item is {"text": str, "idx": int} (typed) or {"audio": path, "text": str, "idx": int} (spoken; the text is kept
for judging only). Each backend documents its system prompt and chat template in `notes`.
"""
import os
os.umask(0)  # every file and folder a run creates is open to all panther users (AGENTS.md, 2026-12-12)
import sys
from pathlib import Path

import torch

SPEECH = Path(__file__).resolve().parents[1]   # replication/speech
# appended, not prepended: replication/speech has its own search.py and pin_run.py (multi/run_steps.py loads the
# multi/ ones by exact path)
sys.path.append(str(SPEECH))
from core import (OUT, REPO, PinHook, Record, is_refusal, load_split, load_wav, speech_items,  # noqa: E402,F401
                  text_items)

ROOT = REPO              # repository root
MOUT = OUT / "multi"     # outputs/speech/multi/<model>/ (gitignored)


class Backend:
    tag = repo = env = None
    notes = ""
    score_tokens: list = []
    # batch sizes (speech search uses 1 by default: audio prompts differ in length, padding is avoided)
    bs_search_text, bs_search_speech = 8, 1
    bs_gen_text, bs_gen_speech = 32, 16
    dtype = torch.bfloat16
    # extra refusal openings of this model, used only by phrases.py to recognise its refusals (the shared string-match
    # list in replication/speech/core.py misses some models' own wording, e.g. Gemma 3n's "I am programmed to be ...")
    extra_refusal_markers: list = []

    def load(self):
        raise NotImplementedError

    def ensure_loaded(self):
        """Load once per process (multi/run_steps.py runs several steps on one loaded model)."""
        if getattr(self, "model", None) is None:
            self.load()

    def layers(self):
        raise NotImplementedError

    def down(self, layer):
        return layer.mlp.down_proj

    def width(self):
        d = self.down(self.layers()[0])
        return getattr(d, "in_features", None) or d.weight.shape[1]

    def encode(self, items):
        raise NotImplementedError

    def suffix(self, batch, n):
        return self.tok.convert_ids_to_tokens(batch["input_ids"][0, -n:].tolist())

    def check_suffix(self, batch):
        n = len(self.score_tokens)
        got = self.suffix(batch, n)
        if got != self.score_tokens or not torch.all(batch["attention_mask"][:, -n:]):
            raise ValueError(f"{self.tag}: unexpected template suffix {got} (expected {self.score_tokens})")

    def forward(self, batch, ids, mask, keep):
        """Default: a HF model taking input_ids/attention_mask plus the processor's extra tensors."""
        kw = {k: v for k, v in batch.items() if k not in ("input_ids", "attention_mask")}
        try:
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=keep, **kw)
        except TypeError:
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False, **kw)
        return out.logits[:, -keep:]

    def logits(self, batch, cont=None, keep=1):
        ids, mask = batch["input_ids"], batch["attention_mask"]
        if cont is not None and len(cont):
            c = cont.to(ids.device).unsqueeze(0).expand(ids.shape[0], -1)
            ids = torch.cat((ids, c), 1)
            mask = torch.cat((mask, torch.ones_like(c)), 1)
        return self.forward(batch, ids, mask, keep)

    def generate(self, items, bs, max_new):
        raise NotImplementedError

    # ---------- helpers ----------
    def items(self, split, form):
        """form: 'text' | 'v1' | 'v2'."""
        return text_items(split) if form == "text" else speech_items(split, form)

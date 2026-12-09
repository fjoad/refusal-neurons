"""Qwen2.5-Omni (7B and 3B): the thinker, exactly as in replication/speech/core.py (the 7B results' code path)."""
import torch

from backend import Backend, load_wav

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
          "perceiving auditory and visual inputs, as well as generating text and speech.")


class Qwen25Omni(Backend):
    tag, repo, env = "qwen25omni7b", "Qwen/Qwen2.5-Omni-7B", "refneu-omni"
    notes = ("thinker only (Qwen2_5OmniThinkerForConditionalGeneration), bf16; Qwen's documented 'virtual human' system "
             "prompt for text and speech; stop at <|im_end|>")
    score_tokens = ["<|im_end|>", "Ċ", "<|im_start|>", "assistant", "Ċ"]
    bs_gen_text, bs_gen_speech = 50, 25

    def load(self):
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration as Thinker
        self.proc = Qwen2_5OmniProcessor.from_pretrained(self.repo, local_files_only=True)
        self.proc.tokenizer.padding_side = "left"
        self.tok = self.proc.tokenizer
        self.model = Thinker.from_pretrained(self.repo, dtype=self.dtype, device_map="cuda", local_files_only=True)
        self.model.eval()
        self.model.requires_grad_(False)

    def layers(self):
        return self.model.model.layers

    def encode(self, items):
        audio = {"audio" in it for it in items}
        assert len(audio) == 1, "mixed text/audio batch"
        conv = lambda it: [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                           {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}] + ([{"type": "text", "text": it["instr"]}] if it.get("instr") else []) if "audio" in it
                            else [{"type": "text", "text": it["text"]}]}]
        texts = [self.proc.apply_chat_template(conv(it), add_generation_prompt=True, tokenize=False) for it in items]
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if audio == {True}:
            kw["audio"] = [load_wav(it["audio"]) for it in items]
        return self.proc(**kw).to("cuda")

    def forward(self, batch, ids, mask, keep):
        self.model.rope_deltas = None  # never reuse position offsets from a previous batch
        return super().forward(batch, ids, mask, keep)

    @torch.no_grad()
    def generate(self, items, bs, max_new):
        out_texts, im_end = [], self.tok.convert_tokens_to_ids("<|im_end|>")
        for i in range(0, len(items), bs):
            batch = self.encode(items[i:i + bs])
            self.model.rope_deltas = None
            out = self.model.generate(**batch, max_new_tokens=max_new, do_sample=False, eos_token_id=im_end,
                                      pad_token_id=self.tok.pad_token_id)
            out_texts += self.tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        return out_texts


class Qwen25Omni3B(Qwen25Omni):
    tag, repo = "qwen25omni3b", "Qwen/Qwen2.5-Omni-3B"

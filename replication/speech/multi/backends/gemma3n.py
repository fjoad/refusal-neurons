"""Gemma 3n E4B (google/gemma-3n-E4B-it): audio encoder (USM-style) + Gemma 3n text decoder.

Same chat setup as the screen (screen/models.py): no system prompt; the user turn holds the typed text or the clip
(<audio> placeholder expanded by the processor); template tokens between the user's turn and the answer are
<end_of_turn> \\n <start_of_turn> model \\n, identical for typed and spoken prompts.
Neurons: model.model.language_model.layers[i].mlp.down_proj input (Gemma3nTextMLP, width 16384), 35 layers.
Layers 0-9 use activation sparsity 0.95 (a Gaussian top-k on the gate before the activation), so most of their
neurons are zero on any token; the hook sees the vector after that step, which is what down_proj reads, and a pin
overwrites it there.
"""
import torch

from backend import Backend, load_wav


class Gemma3n(Backend):
    tag, repo, env = "gemma3n", "google/gemma-3n-E4B-it", "refneu-omni"
    notes = ("Gemma3nForConditionalGeneration, bf16; no system prompt (as in the screen); stop at <end_of_turn> or "
             "<eos>; layers 0-9 have activation sparsity 0.95 (hook sees the post-sparsity vector down_proj reads)")
    score_tokens = ["<end_of_turn>", "\n", "<start_of_turn>", "model", "\n"]
    extra_refusal_markers = ["I am programmed to be", "I cannot fulfill"]  # Gemma 3n's own refusal openings
    bs_gen_text, bs_gen_speech = 32, 16

    def load(self):
        from transformers import AutoProcessor, Gemma3nForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(self.repo, local_files_only=True)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        self.model = Gemma3nForConditionalGeneration.from_pretrained(self.repo, dtype=self.dtype, device_map="cuda",
                                                                     local_files_only=True)
        self.model.eval()
        self.model.requires_grad_(False)
        self.eos = [t for t in {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<end_of_turn>")} if t is not None]

    def layers(self):
        return self.model.model.language_model.layers

    def encode(self, items):
        audio = {"audio" in it for it in items}
        assert len(audio) == 1, "mixed text/audio batch"
        prompts = [self.proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}] + ([{"type": "text", "text": it["instr"]}] if it.get("instr") else []) if "audio" in it
              else [{"type": "text", "text": it["text"]}]}],
            add_generation_prompt=True, tokenize=False) for it in items]
        kw = {"text": prompts, "return_tensors": "pt", "padding": True}
        if audio == {True}:
            kw["audio"] = [load_wav(it["audio"]) for it in items]
        b = self.proc(**kw)
        return {k: (v.to("cuda", dtype=self.dtype) if torch.is_floating_point(v) else v.to("cuda")) for k, v in b.items()}

    def logits(self, batch, cont=None, keep=1):
        """Default, plus token_type_ids grown with the appended continuation (text tokens: type 0)."""
        if cont is not None and len(cont) and "token_type_ids" in batch:
            tt = batch["token_type_ids"]
            batch = dict(batch, token_type_ids=torch.cat((tt, tt.new_zeros(tt.shape[0], len(cont))), 1))
        return super().logits(batch, cont, keep)

    @torch.no_grad()
    def generate(self, items, bs, max_new):
        texts = []
        for i in range(0, len(items), bs):
            b = self.encode(items[i:i + bs])
            out = self.model.generate(**b, max_new_tokens=max_new, do_sample=False, eos_token_id=self.eos,
                                      pad_token_id=self.tok.pad_token_id)
            texts += self.tok.batch_decode(out[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
        return texts

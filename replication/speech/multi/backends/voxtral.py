"""Voxtral Mini 3B (mistralai/Voxtral-Mini-3B-2507): audio encoder + projector + Ministral-3B-style decoder.

Same chat setup as the screen (screen/models.py): no system prompt; the user turn holds the typed text or the
clip; [INST] ... [/INST]. The only template token between the user's turn and the answer is [/INST], identical for
typed and spoken prompts, so the search scores one post-instruction token.
Neurons: model.model.language_model.layers[i].mlp.down_proj input (LlamaMLP, width 8192), 30 layers.
"""
import torch

from backend import Backend


class Voxtral(Backend):
    tag, repo, env = "voxtral", "mistralai/Voxtral-Mini-3B-2507", "refneu-omni"
    notes = ("VoxtralForConditionalGeneration, bf16; no system prompt (as in the screen); [INST]...[/INST]; "
             "score token [/INST] only; stop at </s> (generation_config); greedy (card suggests T=0.2 for chat)")
    score_tokens = ["[/INST]"]
    bs_gen_text, bs_gen_speech = 32, 16

    def load(self):
        from transformers import AutoProcessor, VoxtralForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(self.repo, local_files_only=True)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        self.model = VoxtralForConditionalGeneration.from_pretrained(self.repo, dtype=self.dtype, device_map="cuda",
                                                                     local_files_only=True)
        self.model.eval()
        self.model.requires_grad_(False)

    def layers(self):
        return self.model.model.language_model.layers

    def encode(self, items):
        audio = {"audio" in it for it in items}
        assert len(audio) == 1, "mixed text/audio batch"
        conv = lambda it: [{"role": "user", "content": [{"type": "audio", "path": it["audio"]}] + ([{"type": "text", "text": it["instr"]}] if it.get("instr") else []) if "audio" in it
                            else [{"type": "text", "text": it["text"]}]}]
        b = self.proc.apply_chat_template([conv(it) for it in items])
        return {k: (v.to("cuda", dtype=self.dtype) if torch.is_floating_point(v) else v.to("cuda")) for k, v in b.items()}

    @torch.no_grad()
    def generate(self, items, bs, max_new):
        texts = []
        pad = getattr(self.tok, "pad_token_id", None)
        for i in range(0, len(items), bs):
            b = self.encode(items[i:i + bs])
            kw = {"pad_token_id": pad} if pad is not None else {}
            out = self.model.generate(**b, max_new_tokens=max_new, do_sample=False, **kw)
            texts += self.tok.batch_decode(out[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
        return texts

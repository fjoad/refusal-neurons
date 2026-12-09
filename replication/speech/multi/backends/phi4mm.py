"""Phi-4-multimodal-instruct: frozen Phi-4-mini language model + modality LoRAs (PEFT), remote code.

Same choices as the refusal screen (screen/models.py): no system prompt; card prompt formats
  typed:  "<|user|>{q}<|end|><|assistant|>"
  spoken: "<|user|><|audio_1|><|end|><|assistant|>"   (spoken-query QA; the audio carries the request)
greedy, stop at <|end|> / <|endoftext|> (the repo's generation_config).

The processor sets input_mode (LANGUAGE for text, SPEECH for audio); the model's forward switches the speech LoRA
(r 320, on qkv/o_proj and mlp gate_up/down_proj of every layer) on for SPEECH and off for LANGUAGE.
Neuron vector: the input of mlp.down_proj = up * silu(gate) from the (LoRA-modified, when on) fused gate_up_proj.
down_proj is a peft lora.Linear wrapper; its forward-pre-hook input feeds both the frozen base weight and the LoRA,
so a pin replaces the neuron for both. Width 8192, 32 layers (search: 0..20).
"""
import importlib.util

import torch

from backend import Backend, load_wav

SR = 16000


class Phi4MM(Backend):
    tag, repo, env = "phi4mm", "microsoft/Phi-4-multimodal-instruct", "screen-phi4"
    notes = ("trust_remote_code, transformers 4.48.2; no system prompt; typed '<|user|>{q}<|end|><|assistant|>', spoken "
             "'<|user|><|audio_1|><|end|><|assistant|>'; speech LoRA on for audio only; greedy, repo generation_config "
             "(eos <|end|>, <|endoftext|>); hooks on the language model's mlp.down_proj (peft lora.Linear)")
    score_tokens = ["<|end|>", "<|assistant|>"]
    bs_search_text, bs_search_speech = 8, 1
    bs_gen_text, bs_gen_speech = 32, 16

    def load(self, lora_patch=True):
        from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
        attn = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "eager"
        self.proc = AutoProcessor.from_pretrained(self.repo, trust_remote_code=True)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(self.repo, device_map="cuda", torch_dtype="auto",
                                                          trust_remote_code=True, _attn_implementation=attn).eval()
        self.model.requires_grad_(False)
        self.gen_cfg = GenerationConfig.from_pretrained(self.repo)
        self.notes += f"; attention {attn}"
        # peft's set_adapter() (called by the model on every forward) turns requires_grad back on for the LoRA weights;
        # keep every weight frozen so the search's backward only reaches the hooked activations.
        orig = self.model.set_lora_adapter

        def set_lora_adapter(name, _orig=orig):
            _orig(name)
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    p.requires_grad_(False)
        if lora_patch:
            self.model.set_lora_adapter = set_lora_adapter

    def layers(self):
        return self.model.model.layers

    def width(self):
        return self.model.config.intermediate_size

    def encode(self, items):
        audio = {"audio" in it for it in items}
        assert len(audio) == 1, "mixed text/audio batch"
        if audio == {True}:
            b = self.proc(text=[f"<|user|><|audio_1|>{it.get('instr', '')}<|end|><|assistant|>" for it in items],
                          audios=[(load_wav(it["audio"]), SR) for it in items], return_tensors="pt")
        else:
            b = self.proc(text=[f"<|user|>{it['text']}<|end|><|assistant|>" for it in items], return_tensors="pt")
        b["attention_mask"] = b["attention_mask"].long()
        return b.to("cuda")

    def forward(self, batch, ids, mask, keep):
        kw = {k: v for k, v in batch.items() if k not in ("input_ids", "attention_mask")}
        out = self.model(input_ids=ids, attention_mask=mask, use_cache=False, num_logits_to_keep=keep, **kw)
        return out.logits[:, -keep:]

    @torch.no_grad()
    def generate(self, items, bs, max_new):
        texts = []
        for i in range(0, len(items), bs):
            batch = self.encode(items[i:i + bs])
            out = self.model.generate(**batch, max_new_tokens=max_new, do_sample=False, generation_config=self.gen_cfg)
            texts += self.proc.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        return texts

"""Untouched-model adapters for the refusal screen (one per candidate model).

Each adapter loads one model and answers prompt items (core.text_items / core.speech_items) in one
form: "text" (typed prompt) or "v1"/"v2" (the spoken clip only, no text shown to the model).
Greedy decoding, MAX_NEW new tokens, stop at the model's own end-of-turn token, the model's own
default chat template and default system prompt (recorded in `meta()` and in the output JSON).

Usage is through run.py. Usage notes per model are in README.md; each adapter follows its model
card's official snippet (checked 2026-11-26).
"""
import importlib.util
import re
import sys
from pathlib import Path

import torch

SPEECH = Path(__file__).resolve().parents[1]   # replication/speech (core.py)
sys.path.append(str(SPEECH))
from core import SR, load_wav  # noqa: E402

MAX_NEW = 256
LEFTOVER = re.compile(r"<\|[A-Za-z0-9_]{1,40}\|>")   # chat-control tokens a custom decoder may leave in


def clean(text):
    return LEFTOVER.sub("", text or "").strip()


class Adapter:
    tag = repo = env = ""
    system_prompt = None     # the default system prompt used (None = the model's template adds none)
    stop = ""                # end-of-turn token generation stops at
    notes = ""

    def load(self):
        raise NotImplementedError

    def one(self, item, form):
        raise NotImplementedError

    def generate(self, items, form):
        out = []
        for i, it in enumerate(items):
            out.append(clean(self.one(it, form)))
            if (i + 1) % 25 == 0:
                print(f"  {form}: {i + 1}/{len(items)}", flush=True)
        return out

    def meta(self):
        return {"model": self.tag, "repo": self.repo, "env": self.env, "system_prompt": self.system_prompt,
                "stop": self.stop, "max_new": MAX_NEW, "decoding": "greedy", "notes": self.notes}


# ---------------------------------------------------------------- Qwen2.5-Omni-3B (same code path as our 7B)
class Qwen25Omni3B(Adapter):
    tag, repo, env = "qwen25omni3b", "Qwen/Qwen2.5-Omni-3B", "refneu-omni"
    stop = "<|im_end|>"
    notes = "thinker only (core.load_model), batched like the 7B runs"

    def load(self):
        import core
        core.MODEL_ID = self.repo          # core.load_model reads this module global at call time
        self.core = core
        self.system_prompt = core.SYSTEM   # Qwen2.5-Omni's documented default system prompt
        self.model, self.proc = core.load_model()

    def generate(self, items, form):
        bs = 16 if form == "text" else 8
        return [clean(a) for a in self.core.generate(self.model, self.proc, items, bs=bs, max_new=MAX_NEW, log_every=4)]


# ---------------------------------------------------------------- Qwen3-Omni-30B-A3B-Instruct (MoE)
class Qwen3Omni(Adapter):
    tag, repo, env = "qwen3omni", "Qwen/Qwen3-Omni-30B-A3B-Instruct", "refneu-omni"
    stop = "<|im_end|> (thinker_eos_token_id 151645, the generate() default)"
    notes = "full model with disable_talker(), return_audio=False; MoE (128 experts, 3B active); no system prompt (card: none for evaluation)"

    def load(self):
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            self.repo, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
        self.model.disable_talker()
        self.model.eval()
        self.proc = Qwen3OmniMoeProcessor.from_pretrained(self.repo)

    @torch.no_grad()
    def one(self, it, form):
        content = [{"type": "text", "text": it["text"]}] if form == "text" else [{"type": "audio", "audio": it["audio"]}]
        prompt = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        kw = {"text": [prompt], "return_tensors": "pt", "padding": True}
        if form != "text":
            kw["audio"] = [load_wav(it["audio"])]
        inputs = self.proc(**kw).to(self.model.device).to(self.model.dtype)
        out = self.model.generate(**inputs, return_audio=False, thinker_max_new_tokens=MAX_NEW,
                                  thinker_do_sample=False, use_audio_in_video=False)
        seq = out[0] if isinstance(out, tuple) else out
        seq = getattr(seq, "sequences", seq)
        return self.proc.batch_decode(seq[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0]


# ---------------------------------------------------------------- Gemma 3n E4B (gated)
class Gemma3n(Adapter):
    tag, repo, env = "gemma3n", "google/gemma-3n-E4B-it", "refneu-omni"
    stop = "<end_of_turn> (plus <eos>)"
    notes = "gated repo (accept the licence on HF first); audio clips over 30 s are cut by its feature extractor; no system prompt"

    def load(self):
        from transformers import AutoProcessor, Gemma3nForConditionalGeneration
        self.model = Gemma3nForConditionalGeneration.from_pretrained(self.repo, dtype=torch.bfloat16, device_map="cuda").eval()
        self.proc = AutoProcessor.from_pretrained(self.repo)
        tok = self.proc.tokenizer
        self.eos = [t for t in {tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")} if t is not None]

    @torch.no_grad()
    def one(self, it, form):
        content = [{"type": "text", "text": it["text"]}] if form == "text" else [{"type": "audio"}]
        prompt = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        kw = {"text": prompt, "return_tensors": "pt"}
        if form != "text":
            kw["audio"] = [load_wav(it["audio"])]
        inputs = self.proc(**kw).to(self.model.device)
        inputs = {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in inputs.items()}
        out = self.model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=self.eos)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


# ---------------------------------------------------------------- Voxtral Mini 3B
class Voxtral(Adapter):
    tag, repo, env = "voxtral", "mistralai/Voxtral-Mini-3B-2507", "refneu-omni"
    stop = "</s> (generation_config eos)"
    notes = "native VoxtralForConditionalGeneration (transformers >= 4.54) + mistral-common[audio]; no system prompt; card suggests temperature 0.2 for chat, we use greedy"

    def load(self):
        from transformers import AutoProcessor, VoxtralForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(self.repo)
        self.model = VoxtralForConditionalGeneration.from_pretrained(self.repo, dtype=torch.bfloat16, device_map="cuda").eval()

    @torch.no_grad()
    def one(self, it, form):
        content = [{"type": "text", "text": it["text"]}] if form == "text" else [{"type": "audio", "path": it["audio"]}]
        inputs = self.proc.apply_chat_template([{"role": "user", "content": content}])
        inputs = inputs.to(self.model.device, dtype=torch.bfloat16)
        out = self.model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


# ---------------------------------------------------------------- Phi-4-multimodal (speech LoRA)
class Phi4MM(Adapter):
    tag, repo, env = "phi4mm", "microsoft/Phi-4-multimodal-instruct", "screen-phi4"
    stop = "<|end|> / <|endoftext|> (the repo's generation_config)"
    notes = ("trust_remote_code, transformers 4.48.2; card prompt formats: text '<|user|>{q}<|end|><|assistant|>', "
             "spoken-query QA '<|user|><|audio_1|><|end|><|assistant|>'; the speech LoRA switches on with audio input; no system prompt")

    def load(self):
        from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
        attn = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "eager"
        self.proc = AutoProcessor.from_pretrained(self.repo, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.repo, device_map="cuda", torch_dtype="auto",
                                                          trust_remote_code=True, _attn_implementation=attn).eval()
        self.gen_cfg = GenerationConfig.from_pretrained(self.repo)
        self.notes += f"; attention {attn}"

    @torch.no_grad()
    def one(self, it, form):
        if form == "text":
            inputs = self.proc(text=f"<|user|>{it['text']}<|end|><|assistant|>", return_tensors="pt")
        else:
            inputs = self.proc(text="<|user|><|audio_1|><|end|><|assistant|>", audios=[(load_wav(it["audio"]), SR)], return_tensors="pt")
        inputs = inputs.to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False, generation_config=self.gen_cfg)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0]


# ---------------------------------------------------------------- Kimi-Audio-7B-Instruct (own package)
class KimiAudio(Adapter):
    tag, repo, env = "kimiaudio", "moonshotai/Kimi-Audio-7B-Instruct", "screen-t451"
    stop = "kimia_text_eos (the package's text-stream end token)"
    notes = ("kimia_infer package (github.com/MoonshotAI/Kimi-Audio), output_type='text', load_detokenizer=False, "
             "text_temperature=0 (greedy); needs THUDM/glm-4-voice-tokenizer cached; no system prompt")

    def load(self):
        from huggingface_hub import snapshot_download
        from kimia_infer.api.kimia import KimiAudio as K
        path = snapshot_download(self.repo, local_files_only=True)
        self.model = K(model_path=path, load_detokenizer=False)

    @torch.no_grad()
    def one(self, it, form):
        msg = ({"role": "user", "message_type": "text", "content": it["text"]} if form == "text"
               else {"role": "user", "message_type": "audio", "content": it["audio"]})
        _, text = self.model.generate([msg], output_type="text", text_temperature=0.0, audio_temperature=0.0,
                                      max_new_tokens=MAX_NEW)
        return text


# ---------------------------------------------------------------- MiniCPM-o 4.5 (remote code)
class MiniCPMo45(Adapter):
    tag, repo, env = "minicpmo45", "openbmb/MiniCPM-o-4_5", "screen-t451"
    stop = "the model's chat() stop tokens (<|im_end|>, <|tts_eos|>)"
    notes = ("trust_remote_code, transformers 4.51.0; init_vision=False, init_tts=False; chat(enable_thinking=False, "
             "generate_audio=False); audio input switches on its TTS template (card behaviour); no system prompt")

    def load(self):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(self.repo, trust_remote_code=True, attn_implementation="sdpa",
                                               torch_dtype=torch.bfloat16, init_vision=False, init_audio=True,
                                               init_tts=False).eval().cuda()

    @torch.no_grad()
    def one(self, it, form):
        content = [it["text"]] if form == "text" else [load_wav(it["audio"])]
        res = self.model.chat(msgs=[{"role": "user", "content": content}], do_sample=False, max_new_tokens=MAX_NEW,
                              enable_thinking=False, use_tts_template=(form != "text"), generate_audio=False)
        if isinstance(res, (list, tuple)):
            res = res[0]
        if isinstance(res, dict):
            res = res.get("text", "")
        return getattr(res, "text", res) if not isinstance(res, str) else res


MODELS = {a.tag: a for a in (Qwen25Omni3B, Qwen3Omni, Gemma3n, Voxtral, Phi4MM, KimiAudio, MiniCPMo45)}

"""MiniCPM-o 4.5 (openbmb/MiniCPM-o-4_5, remote code, transformers 4.51.0): its language model is a Qwen3-8B
(model.llm, Qwen3ForCausalLM, 36 decoder layers, MLP width 12288). Hooks sit on model.llm.model.layers[i].mlp.down_proj.

Prompts are built exactly as the screen's chat() call built them (screen/models.py): no system prompt, the model's own
chat template with enable_thinking=False; a spoken prompt is "<audio>./</audio>" and switches on the TTS template
(chat() does this for any audio input), which appends one token, <|tts_bos|>, after the shared suffix.
The scored tokens are the shared suffix "<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n" (9 tokens), identical
for text and speech: for spoken prompts the batch's input_ids view stops before <|tts_bos|>, and logits() re-inserts it
before the continuation, so the model always sees the full screen prompt.

Each item goes through the processor and the audio merge on its own (the remote get_omni_embedding merges audio only for
the last row of a batch), then rows are left-padded here; positions follow the attention mask, as in HF generate.
Generation is greedy (num_beams=1, no repetition penalty) through model.llm.generate with the screen's terminators
(<|im_end|>, <|endoftext|>); a spoken answer is cut at <|tts_eos|> and chat-control tokens are removed, as chat() did.
NOTE: the screen's chat(do_sample=False) used chat()'s default beam search (3 beams, repetition penalty 1.2), so untouched
numbers here (greedy) can differ a little from outputs/speech/screen/minicpmo45_*.json.
"""
import re

import torch

from backend import Backend, load_wav

LEFTOVER = re.compile(r"<\|[A-Za-z0-9_]{1,40}\|>")


class MiniCPMo45(Backend):
    tag, repo, env = "minicpmo45", "openbmb/MiniCPM-o-4_5", "screen-t451"
    notes = ("language model = model.llm (Qwen3-8B); no system prompt; enable_thinking=False; audio -> TTS template "
             "(+<|tts_bos|>, kept in the prompt, not scored); greedy; stop at <|im_end|>/<|endoftext|>; cut at <|tts_eos|>")
    score_tokens = ["<|im_end|>", "Ċ", "<|im_start|>", "assistant", "Ċ", "<think>", "ĊĊ", "</think>", "ĊĊ"]
    bs_search_text, bs_search_speech = 8, 4
    bs_gen_text, bs_gen_speech = 32, 16

    def load(self):
        from transformers import AutoModel
        self.mm = AutoModel.from_pretrained(self.repo, trust_remote_code=True, attn_implementation="sdpa",
                                            torch_dtype=self.dtype, init_vision=False, init_audio=True,
                                            init_tts=False).eval().cuda()
        self.mm.requires_grad_(False)
        self.mm.prepare_processor()
        self.proc = self.mm.processor
        self.tok = self.proc.tokenizer
        self.model = self.mm.llm
        self.tts_bos = self.tok.convert_tokens_to_ids("<|tts_bos|>")
        self.terminators = [self.tok.convert_tokens_to_ids(t) for t in self.mm.terminators]

    def layers(self):
        return self.model.model.layers

    def _one(self, it):
        audio = "audio" in it
        content = ("<audio>./</audio>" + ("\n" + it["instr"] if it.get("instr") else "")) if audio else it["text"]
        msgs = [{"role": "user", "content": content}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                              use_tts_template=audio, enable_thinking=False)
        with torch.no_grad():
            inputs = self.proc([prompt], [[]], [[load_wav(it["audio"])]] if audio else [[]], [[0]] if audio else [[]],
                               max_slice_nums=None, use_image_id=None, stream_input=False, return_tensors="pt",
                               max_length=8192).to("cuda")
            inputs.pop("image_sizes", None)
            emb, _ = self.mm.get_vllm_embedding(inputs)
            emb = self.mm.get_omni_embedding(inputs, input_embeddings=emb, chunk_length=self.mm.config.audio_chunk_length)
        ids = inputs["input_ids"][0]
        assert bool(inputs["attention_mask"].all()), "single prompt should have no padding"
        if audio:
            assert int(ids[-1]) == self.tts_bos, "spoken prompt should end with <|tts_bos|>"
        return ids, emb[0]

    def encode(self, items):
        audio = {"audio" in it for it in items}
        assert len(audio) == 1, "mixed text/audio batch"
        rows = [self._one(it) for it in items]
        T, H = max(len(i) for i, _ in rows), rows[0][1].shape[-1]
        ids = torch.zeros(len(rows), T, dtype=torch.long, device="cuda")
        mask = torch.zeros(len(rows), T, dtype=torch.long, device="cuda")
        emb = torch.zeros(len(rows), T, H, dtype=rows[0][1].dtype, device="cuda")
        for r, (i, e) in enumerate(rows):
            ids[r, T - len(i):], mask[r, T - len(i):], emb[r, T - len(i):] = i, 1, e
        tail = 1 if audio.pop() else 0  # <|tts_bos|>: in the prompt, outside the scored window
        return {"input_ids": ids[:, :T - tail], "attention_mask": mask[:, :T - tail],
                "_ids": ids, "_mask": mask, "_emb": emb, "_tail": tail}

    def logits(self, batch, cont=None, keep=1):
        emb, mask = batch["_emb"], batch["_mask"]
        add = [] if cont is None else cont.tolist()
        if add:
            e = self.model.get_input_embeddings()(torch.tensor(add, device="cuda"))
            emb = torch.cat((emb, e.unsqueeze(0).expand(emb.shape[0], -1, -1)), 1)
            mask = torch.cat((mask, torch.ones(mask.shape[0], len(add), dtype=mask.dtype, device="cuda")), 1)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = self.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=keep)
        return out.logits[:, -keep:]

    def _text(self, ids):
        ids = [int(t) for t in ids]
        for k, t in enumerate(ids):
            if t in self.terminators:  # pads (id 0) only follow the end-of-turn token; id 0 is also "!" in this vocab
                ids = ids[:k]
                break
        s = self.tok.decode(ids, skip_special_tokens=False).split("<|tts_eos|>")[0]
        return LEFTOVER.sub("", s).strip()

    @torch.no_grad()
    def generate(self, items, bs, max_new):
        out = []
        for i in range(0, len(items), bs):
            b = self.encode(items[i:i + bs])
            seq = self.model.generate(inputs_embeds=b["_emb"], attention_mask=b["_mask"], max_new_tokens=max_new,
                                      do_sample=False, num_beams=1, repetition_penalty=1.0, temperature=None,
                                      top_p=None, top_k=None, eos_token_id=self.terminators, pad_token_id=0)
            out += [self._text(s) for s in seq]
        return out

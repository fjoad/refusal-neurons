"""Kimi-Audio-7B-Instruct (moonshotai, kimia_infer package from ~/repos/Kimi-Audio, patched for text-only turns).

The model (KimiAudio.alm, MoonshotKimiaForCausalLM) reads two parallel token streams summed into one embedding per
position: an audio stream (speech tokens, special tokens; plus Whisper features merged into the speech positions) and a
text stream (text tokens or <|im_kimia_text_blank|>). All shared decoder layers (alm.model.layers) feed the text head
(lm_head); the 6 "MIMO" layers branch off at layer 21 for the audio head only and are not searched. Hooks sit on
alm.model.layers[i].mlp.down_proj (Qwen2MLP, width 18944; config intermediate_size).

Prompts are the package's own (prompt_manager.get_prompt([user message], output_type="text")), as in the screen: no
system prompt. A spoken prompt ends <|im_media_end|> <|im_kimia_speech_ct_id|> <|im_msg_end|> <|im_kimia_assistant_msg_start|>
(audio stream, blank text stream); a typed one ends <last text token> <|im_msg_end|> <|im_kimia_assistant_msg_start|>
(the package adds the ct token only after speech). The scored tokens are the two shared positions (score_tokens: "audio|text").

Embeddings are computed per prompt exactly as MoonshotKimiaModel.forward does (audio embedding + VQ-adapted Whisper
features at the speech positions, times sqrt 2, + text embedding), then rows are left-padded; the model is called with
inputs_embeds, a padding mask (its flash-attention varlen path) and positions that follow the mask. Generation mirrors the
package's _generate_loop for output_type="text": greedy text token, the audio stream fed <|im_kimia_text_blank|>, stop at
<|im_kimia_text_eos|>; text decoded with the package's text tokenizer (ids below kimia_token_offset).
"""
from types import SimpleNamespace

import torch

from backend import Backend


class _Tok:
    """The package's tiktoken tokenizer behind the small interface the pipeline uses."""

    def __init__(self, t):
        self.t = t

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=self.t.encode(text, bos=False, eos=False))

    def decode(self, ids):
        return self.t.decode([int(i) for i in ids])


class KimiAudio(Backend):
    tag, repo, env = "kimiaudio", "moonshotai/Kimi-Audio-7B-Instruct", "screen-t451"
    notes = ("kimia_infer prompt (no system prompt); shared decoder layers alm.model.layers (MIMO audio-head layers not "
             "searched); two-stream embeddings computed per prompt, left-padded; greedy; audio stream blank; stop at "
             "<|im_kimia_text_eos|>")
    # The package adds <|im_kimia_speech_ct_id|> only after a spoken user turn, so typed and spoken prompts share the last
    # two positions only: these are the scored tokens.
    score_tokens = ["<|im_msg_end|>|<|im_kimia_text_blank|>", "<|im_kimia_assistant_msg_start|>|<|im_kimia_text_blank|>"]
    bs_search_text, bs_search_speech = 8, 4
    bs_gen_text, bs_gen_speech = 32, 16

    def load(self):
        from huggingface_hub import snapshot_download
        from kimia_infer.api.kimia import KimiAudio as K
        self.k = K(model_path=snapshot_download(self.repo, local_files_only=True), load_detokenizer=False)
        self.model = self.k.alm
        self.model.eval()
        self.model.requires_grad_(False)
        self.x, self.pm = self.k.extra_tokens, self.k.prompt_manager
        self.tok = _Tok(self.pm.text_tokenizer)
        self.names = {getattr(self.x, f): f"<|{n}|>" for f, n in (
            ("kimia_speech_ct_id", "im_kimia_speech_ct_id"), ("msg_end", "im_msg_end"),
            ("kimia_assistant_msg_start", "im_kimia_assistant_msg_start"), ("kimia_text_blank", "im_kimia_text_blank"),
            ("kimia_user_msg_start", "im_kimia_user_msg_start"), ("media_begin", "im_media_begin"),
            ("media_end", "im_media_end"))}

    def layers(self):
        return self.model.model.layers

    def _embed(self, a_ids, t_ids, cmask, feats):
        """MoonshotKimiaModel.forward's input embedding for one prompt ([1, T] ids) -> [T, H]."""
        m = self.model.model
        emb = m.embed_tokens(a_ids)
        if m.use_whisper_feature and feats:
            starts, ends = (a_ids == m.kimia_media_begin).nonzero(), (a_ids == m.kimia_media_end).nonzero()
            exp = torch.zeros(emb.shape[1], feats[0].shape[-1], device="cuda", dtype=feats[0].dtype)
            assert (ends - starts).sum() - starts.shape[0] == cmask.sum()
            for seg, ((_, s), (_, e)) in enumerate(zip(starts, ends)):
                n = e - (s + 1)
                exp[s + 1:e] = feats[seg].squeeze(0)[:n]
            w = m.vq_adaptor(exp.unsqueeze(0).transpose(0, 1)).transpose(0, 1) * cmask[:, :, None]
            both = (emb + w) * torch.sqrt(torch.tensor(2.0, dtype=w.dtype, device="cuda"))
            emb = emb * (~cmask[:, :, None]) + both * cmask[:, :, None]
        if t_ids.sum() != 0:
            emb = emb + m.embed_tokens(t_ids)
        return emb[0]

    def _one(self, it):
        if "audio" in it:
            msgs = [{"role": "user", "message_type": "audio", "content": it["audio"]}]
            if it.get("instr"):  # clip + short typed instruction (RedVox): two user messages, clip first
                msgs.append({"role": "user", "message_type": "text", "content": it["instr"]})
        else:
            msgs = [{"role": "user", "message_type": "text", "content": it["text"]}]
        with torch.no_grad():  # audio tokenizer and Whisper run here; no graph needed (hooks sit on later layers)
            h = self.pm.get_prompt(msgs, output_type="text")
            a_ids, t_ids, cmask, _, _ = h.to_tensor()
            a_ids, t_ids, cmask = a_ids.cuda(), t_ids.cuda(), cmask.cuda()
            e = self._embed(a_ids, t_ids, cmask, [f.cuda() for f in h.continuous_feature])
        return a_ids[0], t_ids[0], e

    def encode(self, items):
        assert len({"audio" in it for it in items}) == 1, "mixed text/audio batch"
        rows = [self._one(it) for it in items]
        T, H = max(len(a) for a, _, _ in rows), rows[0][2].shape[-1]
        a = torch.zeros(len(rows), T, dtype=torch.long, device="cuda")
        t, mask = torch.zeros_like(a), torch.zeros_like(a)
        emb = torch.zeros(len(rows), T, H, dtype=rows[0][2].dtype, device="cuda")
        for r, (ai, ti, e) in enumerate(rows):
            n = len(ai)
            a[r, T - n:], t[r, T - n:], mask[r, T - n:], emb[r, T - n:] = ai, ti, 1, e
        return {"input_ids": a, "attention_mask": mask, "_text_ids": t, "_emb": emb}

    def suffix(self, batch, n):
        name = lambda i: self.names.get(int(i), str(int(i)))
        return [f"{name(x)}|{name(y)}" for x, y in zip(batch["input_ids"][0, -n:], batch["_text_ids"][0, -n:])]

    def _step_emb(self, text_ids):
        m = self.model.model
        blank = torch.full_like(text_ids, self.x.kimia_text_blank)
        return m.embed_tokens(blank) + m.embed_tokens(text_ids)

    def logits(self, batch, cont=None, keep=1):
        emb, mask = batch["_emb"], batch["attention_mask"]
        if cont is not None and len(cont):
            c = cont.to("cuda").unsqueeze(0).expand(emb.shape[0], -1)
            emb = torch.cat((emb, self._step_emb(c)), 1)
            mask = torch.cat((mask, torch.ones_like(c)), 1)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        hidden = self.model.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=False,
                                  return_dict=False)[0]
        return self.model.lm_head(hidden[:, -keep:])

    @torch.no_grad()
    def generate(self, items, bs, max_new):
        out, eos = [], self.x.kimia_text_eos
        for i in range(0, len(items), bs):
            b = self.encode(items[i:i + bs])
            emb, mask = b["_emb"], b["attention_mask"]
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            o = self.model.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=True,
                                 return_dict=False)
            hidden, past, last = o[0], o[2], pos[:, -1]
            B = emb.shape[0]
            done = torch.zeros(B, dtype=torch.bool, device="cuda")
            toks = [[] for _ in range(B)]
            for _ in range(max_new):
                nxt = self.model.lm_head(hidden[:, -1]).float().argmax(-1)
                for r in range(B):
                    if not done[r]:
                        if int(nxt[r]) == eos:
                            done[r] = True
                        else:
                            toks[r].append(int(nxt[r]))
                if bool(done.all()):
                    break
                nxt = torch.where(done, torch.full_like(nxt, self.x.kimia_text_blank), nxt)
                mask = torch.cat((mask, torch.ones(B, 1, dtype=mask.dtype, device="cuda")), 1)
                last = last + 1
                o = self.model.model(inputs_embeds=self._step_emb(nxt[:, None]), attention_mask=mask,
                                     position_ids=last[:, None], past_key_values=past, use_cache=True, return_dict=False)
                hidden, past = o[0], o[2]
            off = self.k.kimia_token_offset
            out += [self.pm.text_tokenizer.decode([t for t in tk if t < off]) for tk in toks]
        return out

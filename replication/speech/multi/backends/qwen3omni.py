"""Qwen3-Omni-30B-A3B-Instruct (thinker), a mixture-of-experts model: the MoE adaptation of "one MLP neuron".

Architecture (thinker text decoder, transformers 5.17 Qwen3OmniMoeThinkerTextSparseMoeBlock): 48 decoder layers,
every one an MoE block (mlp_only_layers = [], decoder_sparse_step = 1, no shared expert); 128 experts per layer,
8 routed per token (softmax router, top-8 renormalised: norm_topk_prob = true); each expert is a SwiGLU MLP with
intermediate size 768 (gate_up_proj [128, 1536, 2048], down_proj [128, 2048, 768]).

Neuron definition. A neuron is (layer, expert e, unit i), indexed f = e * 768 + i (width 128 * 768 = 98,304;
decode e = f // 768, i = f % 768). Its value at a token is the expert's pre-down_proj activation
act(gate_e) * up_e at unit i when expert e is routed for that token, and 0 when it is not (an unrouted expert
contributes nothing to the output). This is Apple's pre-down_proj neuron, read per expert.

Implementation. Each MoE block's forward is replaced by an equivalent one that (1) routes exactly as the original,
(2) computes the routed experts' activations and scatters them into a dense H [batch, seq, 98,304] (zeros where an
expert is not routed), (3) passes H through `mlp.neuron_proxy` (identity; the generic pipeline's search and pin hooks
sit on it, so it plays the role of down_proj in dense models), and (4) computes the block output FROM the proxy's
output: out = sum over routed e of w_e * down_e(H[e-slice]). Gradients w.r.t. H are therefore the true ones, and only
routed experts are computed (H is dense only as a container). Checked: with no hooks the patched model's logits equal
the original's (smoke job, text and audio).

Pin caveat (MoE). PinHook sets H[..., f] = v at every token, but the output reads H only where expert e is routed,
so the pin acts only on tokens routed to e. Routing itself is not changed by the pin at that layer (it can change at
later layers, through the residual stream).

Template: Qwen3-Omni's own chat template with no system message (as in the screen, card: none for evaluation);
text and speech end with the same post-instruction tokens. Stop at <|im_end|> (151645).
"""
import types

import torch
import torch.nn.functional as F

from backend import Backend, load_wav


def moe_forward(self, hidden_states):
    B, T, D = hidden_states.shape
    x = hidden_states.reshape(-1, D)
    _, weights, selected = self.gate(x)                 # [N, k] routing weights (renormalised), [N, k] expert ids
    ex = self.experts
    E, I, N = ex.num_experts, ex.intermediate_dim, x.shape[0]
    with torch.no_grad():
        mask = F.one_hot(selected, num_classes=E).permute(2, 1, 0)   # [E, k, N]
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()
    routes, vals = [], []
    for e in hit:
        pos, tok = torch.where(mask[e])
        gate, up = F.linear(x[tok], ex.gate_up_proj[e]).chunk(2, dim=-1)
        vals.append(ex.act_fn(gate) * up)
        routes.append((e, pos, tok))
    tok_all = torch.cat([t for _, _, t in routes])
    exp_all = torch.cat([torch.full_like(t, e) for e, _, t in routes])
    H = x.new_zeros(N, E, I).index_put((tok_all, exp_all), torch.cat(vals))   # one scatter; zeros = not routed
    H = self.neuron_proxy(H.view(B, T, E * I)).view(N, E, I)                  # hooks (search / pin) act here
    ys = [F.linear(H[tok, e], ex.down_proj[e]) * weights[tok, pos, None] for e, pos, tok in routes]
    out = torch.zeros_like(x).index_add(0, tok_all, torch.cat(ys).to(x.dtype))
    return out.view(B, T, D)


class NeuronProxy(torch.nn.Identity):
    """Identity module; forward-pre-hooks (search, pin) see the dense neuron tensor H [B, T, E*I]."""

    def __init__(self, width):
        super().__init__()
        self.in_features = width


class Qwen3Omni(Backend):
    tag, repo, env = "qwen3omni", "Qwen/Qwen3-Omni-30B-A3B-Instruct", "refneu-omni"
    notes = ("thinker of Qwen3OmniMoeForConditionalGeneration (talker disabled), bf16, sdpa; no system prompt; stop "
             "<|im_end|>; MoE neuron f = expert*768 + unit (width 98,304), value 0 where the expert is not routed; "
             "pins act only on tokens routed to the neuron's expert")
    score_tokens = ["<|im_end|>", "Ċ", "<|im_start|>", "assistant", "Ċ"]
    bs_search_text, bs_search_speech = 8, 1
    bs_gen_text, bs_gen_speech = 32, 16

    def load(self, patch=True):
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        full = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            self.repo, dtype=self.dtype, device_map="cuda", attn_implementation="sdpa", local_files_only=True)
        full.disable_talker()
        self.full = full.eval()
        self.full.requires_grad_(False)
        self.model = full.thinker
        self.proc = Qwen3OmniMoeProcessor.from_pretrained(self.repo, local_files_only=True)
        self.proc.tokenizer.padding_side = "left"
        self.tok = self.proc.tokenizer
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if patch:
            self.patch()

    def patch(self):
        for layer in self.layers():
            moe = layer.mlp
            moe.neuron_proxy = NeuronProxy(moe.experts.num_experts * moe.experts.intermediate_dim).to("cuda")
            moe.forward = types.MethodType(moe_forward, moe)

    def unpatch(self):
        for layer in self.layers():
            layer.mlp.__dict__.pop("forward", None)

    def layers(self):
        return self.model.model.layers

    def down(self, layer):
        return layer.mlp.neuron_proxy

    def width(self):
        ex = self.layers()[0].mlp.experts
        return ex.num_experts * ex.intermediate_dim

    def encode(self, items):
        audio = {"audio" in it for it in items}
        assert len(audio) == 1, "mixed text/audio batch"
        conv = lambda it: [{"role": "user", "content": [{"type": "audio", "audio": it["audio"]}] + ([{"type": "text", "text": it["instr"]}] if it.get("instr") else []) if "audio" in it
                            else [{"type": "text", "text": it["text"]}]}]
        texts = [self.proc.apply_chat_template(conv(it), add_generation_prompt=True, tokenize=False) for it in items]
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if audio == {True}:
            kw["audio"] = [load_wav(it["audio"]) for it in items]
        return self.proc(**kw).to("cuda").to(self.dtype)

    def _reset_rope(self):
        self.model.rope_deltas = None
        base = getattr(self.model, "model", None)
        if base is not None and hasattr(base, "rope_deltas"):
            base.rope_deltas = None

    def forward(self, batch, ids, mask, keep):
        self._reset_rope()
        return super().forward(batch, ids, mask, keep)

    @torch.no_grad()
    def generate(self, items, bs, max_new):
        texts = []
        for i in range(0, len(items), bs):
            batch = self.encode(items[i:i + bs])
            self._reset_rope()
            out = self.model.generate(**batch, max_new_tokens=max_new, do_sample=False, eos_token_id=self.im_end,
                                      pad_token_id=self.tok.pad_token_id, use_audio_in_video=False)
            seq = getattr(out, "sequences", out)
            texts += [t.strip() for t in self.tok.batch_decode(seq[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]
        return texts

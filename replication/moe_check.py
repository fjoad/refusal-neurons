"""Check of omni.py's mixture-of-experts case on a small random model: no download, CPU, a few seconds.

omni.py reads and pins a neuron at the input of mlp.down_proj. A mixture-of-experts text model (Qwen/Qwen3-30B-A3B,
the model Qwen3-Omni is built on) has no such module: each block has a router and a list of experts, each with its
own down_proj. omni.patch_experts lays the routed experts' values out as one neuron vector per token and computes the
block's output from it. This script builds a Qwen3-MoE model with random weights and a small size and checks:
  1. omni.layers_of finds the decoder layers and patches every block; the width is experts * units;
  2. with no hook the patched model's logits are the original model's (largest difference printed);
  3. a neuron's recorded value is 0 exactly at the tokens its expert is not routed for;
  4. pinning a neuron changes the logits, and pinning it to the value it already has changes nothing;
  5. the gradient of the loss with respect to the neuron vector is non-zero only for routed experts.
Exits with an error if any check fails. It does not load Qwen3-30B-A3B itself: the first real run is its smoke step
(scripts/jobs/omni_backend.sh Qwen/Qwen3-30B-A3B smoke).
Usage: sbatch scripts/cpu.sh replication/moe_check.py
"""
import torch
import torch.nn.functional as F

import omni
from neuron_check import NeuronHook


def main():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(0)
    E, I, K = 8, 16, 2
    cfg = Qwen3MoeConfig(vocab_size=211, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=64, num_experts=E, num_experts_per_tok=K,
                         moe_intermediate_size=I, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[])
    model = Qwen3MoeForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (3, 11))
    with torch.no_grad():
        before = model(input_ids=ids).logits
    omni.FAMILY = "text"
    layers = omni.layers_of(model)
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'ok  ' if passed else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)

    check("1. layers found and patched", len(layers) == 3 and all(hasattr(l.mlp, "neuron_proxy") for l in layers)
          and omni.width_of(layers[0]) == E * I, f"{len(layers)} layers, width {omni.width_of(layers[0])}")
    with torch.no_grad():
        after = model(input_ids=ids).logits
    diff = (before - after).abs().max().item()
    check("2. same logits with no hook", diff < 1e-5, f"largest difference {diff:.2e}")

    # 3. routing of layer 1, worked out from the router by itself, against where the recorded values are zero
    layer, grabbed = 1, {}
    h_in = layers[layer].mlp.register_forward_pre_hook(lambda m, a: grabbed.__setitem__("x", a[0].detach()))
    rec = NeuronHook(slice(None))
    h_px = omni.down_of(layers[layer]).register_forward_pre_hook(rec)
    with torch.no_grad():
        model(input_ids=ids)
    h_in.remove(); h_px.remove()
    x = grabbed["x"].reshape(-1, cfg.hidden_size)
    chosen = torch.topk(F.softmax(layers[layer].mlp.gate(x), dim=1), K, dim=-1)[1]              # [tokens, K]
    routed = torch.zeros(x.shape[0], E, dtype=torch.bool).scatter_(1, chosen, True)             # [tokens, E]
    H = rec.records[0].reshape(-1, E, I)
    check("3. zero exactly where the expert is not routed", bool((H[~routed] == 0).all()) and bool((H[routed].abs().sum(-1) > 0).all()),
          f"{int(routed.sum())} routed (token, expert) pairs of {routed.numel()}")

    # 4. a pin on a neuron of the expert routed most often in this layer
    e = int(routed.sum(0).argmax())
    f = e * I + 3
    pin = NeuronHook(f)
    pin.value = 5.0
    h = omni.down_of(layers[layer]).register_forward_pre_hook(pin)
    with torch.no_grad():
        pinned = model(input_ids=ids).logits
    h.remove()
    moved = (pinned - after).abs().amax(-1).reshape(-1)       # per token (all tokens after a routed one can move too)
    first = int(routed[:, e].reshape(3, 11)[0].nonzero()[0]) if routed[:, e].reshape(3, 11)[0].any() else None
    check("4a. the pin changes the logits", moved.max().item() > 1e-4, f"largest change {moved.max().item():.3f}")
    if first is not None and first > 0:   # causal model: tokens before the first routed token of a row cannot change
        early = (pinned - after)[0, :first].abs().max().item()
        check("4b. no change before the first token routed to that expert", early < 1e-5, f"largest change there {early:.2e}")

    class Same:   # pins the neuron to the value it already has: the output must not move
        def __call__(self, module, args):
            hcl = args[0].clone()
            hcl[..., f] = args[0][..., f]
            return (hcl,)
    h = omni.down_of(layers[layer]).register_forward_pre_hook(Same())
    with torch.no_grad():
        same = model(input_ids=ids).logits
    h.remove()
    check("4c. rewriting a neuron with its own value changes nothing", (same - after).abs().max().item() < 1e-5)

    # 5. the gradient with respect to the neuron vector
    kept = {}

    def keep(module, args):
        args[0].retain_grad()
        kept["H"] = args[0]
    h = omni.down_of(layers[layer]).register_forward_pre_hook(keep)
    model(input_ids=ids).logits[:, -1].logsumexp(-1).sum().backward()
    h.remove()
    g = kept["H"].grad.reshape(-1, E, I)
    check("5. gradient only for routed experts", bool((g[~routed] == 0).all()) and g[routed].abs().sum().item() > 0,
          f"gradient size on routed pairs {g[routed].abs().sum().item():.3e}")
    if not ok:
        raise SystemExit("moe_check: a check FAILED")
    print("moe_check: all checks passed")


if __name__ == "__main__":
    main()

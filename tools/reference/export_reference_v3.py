"""Export Basal 3.0.5, 3.0.6 or 3.0.7 readouts for basal compare. Set BASAL_UPSTREAM to
the checkout (and BASAL_UPSTREAM_REVISION for a copy without .git). --out must be new.

For Omni 2.0 Nano and Mini on 3.0.7, use --mode edge --gguf FILE with the
base model directory and a trusted Edge library. Edge defaults to CPU.
CUDA graphs accept --table-offload on. For Mini W8A16 add --mode int8.

Eager Omni and Cortex use upstream forwards. --cortex-stream-fp32 keeps the
original BF16 layers on CPU for eager FP32 on CPU or CUDA. This adaptation is
required for eager Cortex Edge. It decodes the shipped U1 cache into FP32
weights and does not simulate FP8 serving. Eager Bielik uses Hugging Face Llama
with an explicit two-way mask. Use --mode fast or fast-nocompile on CUDA for
the upstream LlamaGraph forward and Cortex Compact (BF16 text only).
Max Compact and Expert Compact require 3.0.6 or 3.0.7. Ultra Compact also runs on 3.0.5.
Use --orders 1 for the shipped Compact calibration and BASAL_DEVICE=cuda:N to
select a GPU. For Compact since 3.0.6, orders[].varloop records the selected pass,
exit mode and padded batch shape alongside each order's logits.

For Cortex, omitted --varloop-* options keep the upstream checkpoint defaults.
At one pass, early exit and LoopCD have no effect. The manifest records the
resolved settings and upstream calibration warnings. A calibration without a
recorded VarLoop operating point cannot establish a match for these settings.
The captured logits require host copies, so these runs cannot measure latency.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
UPSTREAM = Path(os.environ["BASAL_UPSTREAM"]).resolve()
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "clients/python")]

import numpy as np
import torch
import basal
from basal import server
from basal.engine import EagerBackend, is_u1a16_compact, two_way_rows
from basal.prompt import RequestError, lang_of, model_two_way
from basal.request import text_of
from basal.varloop import VarLoopForward, needs_deep
from basal.v6v7_ext import V6_CTRL_FILE, V7_CTRL_FILE, has_v6v7_controller
from export_reference import bench_items, sha256, softmax, system_one_cases, versions
from export_reference_v2 import pack_meta


class BielikBackend(EagerBackend):
    """Upstream has no eager two-way Llama. Keep its tokenizer and code readout."""

    def __init__(self, model_dir, dtype, device, **kwargs):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.dev = device
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=getattr(torch, dtype), attn_implementation="eager"
        ).to(device).eval()
        self.head = self.model.get_output_embeddings()
        self.softcap = None
        self.two_way = model_two_way(model_dir)

    @torch.no_grad()
    def run_shared(self, groups, policy=None):
        out = []
        for prompts, codes in groups:
            ids = self.encode(prompts)
            hidden = []
            for row, both in zip(ids, two_way_rows(ids, self.two_way), strict=True):
                x = torch.tensor([row], device=self.dev)
                # HF passes a 4-D additive mask through unchanged. All zeros
                # permit every key in the unpadded row. None uses causal attention.
                mask = None
                if both:
                    mask = torch.zeros((1, 1, len(row), len(row)), dtype=self.model.dtype, device=self.dev)
                h = self.model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
                hidden.append(h[0, -1].clone())
            out.append(self._codes(torch.stack(hidden).float(), codes))
        return out


# SHA-256 of the original Remek Cortex 1.0 caches. GraphBackend can repack
# stale/missing caches from dense weights. A reference must use the shipped bytes.
EDGE_CACHES = {
    "basal-cortex-1.0-edge": "ddd125716bec8ea0023eed5daadaf319b2e23b6a5b4d58717d614dde2051ffae",
    "basal-cortex-1.0-expert-edge": "59ec86e483d2043b58cf7b555fbca0e8147e31e56e723d32168e84e5a90a3775",
    "basal-cortex-1.0-ultra-edge": "5bf72265820a22844ae418f8dad0e23a2d0264cdd493c4f823817b2d125946f7",
}


def load_edge_cache(model_dir, name, layers):
    """Replace only the Edge dense projections in the CPU weight dictionaries."""
    from basal.file_identity import verified_file
    from safetensors.torch import load_file

    meta = json.loads((model_dir / "u1a16_gauge_meta.json").read_text())
    indices = meta["u1_layers"]
    if (meta["name"] != name or meta.get("u1_embed") or meta.get("physical_compact")
            or not isinstance(indices, list) or not indices
            or not all(type(i) is int and 0 <= i < len(layers) for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError("invalid Cortex Edge U1 metadata")
    spec = server._vl_norm_u1_layers(",".join(map(str, indices)))
    if spec != meta["spec"]:
        raise ValueError("U1 layer list disagrees with cache spec")
    path = model_dir / f"u1_a16_cache_{spec}_emb0.safetensors"
    digest = verified_file(path)[1]
    if digest != EDGE_CACHES[name]:
        raise ValueError(f"{path.name} is not the released U1 cache for {name}")
    cache = load_file(str(path), device="cpu")
    # VarLoopGemma4Graph._merge stacks gate then up. Eager reads them separately.
    projections = {
        "q_proj": ("self_attn.q_proj.weight",),
        "k_proj": ("self_attn.k_proj.weight",),
        "v_proj": ("self_attn.v_proj.weight",),
        "o_proj": ("self_attn.o_proj.weight",),
        "down_proj": ("mlp.down_proj.weight",),
        "gu": ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
    }
    for i in indices:
        for key, names in projections.items():
            q = cache.pop(f"L{i}.{key}.q")
            s = cache.pop(f"L{i}.{key}.s")
            for dest, codes, scales in zip(names, q.chunk(len(names)), s.chunk(len(names)), strict=True):
                rows, cols = layers[i][dest].shape
                if (cols % 32 or codes.dtype != torch.uint8 or codes.shape != (rows, cols // 2)
                        or scales.dtype != torch.float16 or scales.shape != (rows, cols // 32)):
                    raise ValueError(f"invalid U1 tensors for layer {i} {dest}")
                layers[i][dest] = codes, scales
    if cache:
        raise ValueError(f"unexpected U1 tensors in {path.name}")
    return dict(file=path.name, sha256=digest, spec=spec, decoder="basal.u1_a16_triton.dequant_u1_had16_a16_rows")


class StreamedVarLoop(VarLoopForward):
    """The eager forward calls _run_layer directly, bypassing decoder module hooks."""

    def __init__(self, model, model_dir, name, **kwargs):
        from basal.llama_graph import bidir_layers_of

        super().__init__(model, model_dir, two_way=model_two_way(model_dir),
                         bidir_layers=bidir_layers_of(model_dir), **kwargs)
        # state_dict retains the BF16 CPU storage. The module keeps only
        # shapes between calls. This also covers MoE parameters and layer_scalar.
        self.host = [layer.state_dict() for layer in self.layers]
        self.lm.layers.to(device="meta", dtype=torch.float32)
        self.u1 = None
        if name in EDGE_CACHES:
            from basal import u1_a16_triton

            self.u1 = load_edge_cache(model_dir, name, self.host)
            self.rotation = u1_a16_triton.get_had16_3_matrix(self.dev, torch.float32)
            self.decode = u1_a16_triton.dequant_u1_had16_a16_rows

    def _run_layer(self, phys_idx, *args, **kwargs):
        layer = self.layers[phys_idx]
        state = {}
        for key, weight in self.host[phys_idx].items():
            if isinstance(weight, tuple):
                q, s = weight
                state[key] = self.decode(q.to(self.dev), s.to(self.dev), self.rotation, out_dtype=torch.float32)
            else:
                state[key] = weight.to(self.dev, dtype=torch.float32, non_blocking=True)
        # EagerBackend serializes run_shared and disables autograd. No layer
        # weights need to survive the call, even when Core runs another pass.
        try:
            layer.load_state_dict(state, assign=True)
            if any(t.dtype != torch.float32 or t.device != self.dev for t in state.values()):
                raise RuntimeError(f"invalid FP32 placement for Cortex layer {phys_idx}")
            return super()._run_layer(phys_idx, *args, **kwargs)
        finally:
            layer.to("meta")


class StreamedCortexBackend(EagerBackend):
    """Build the upstream Gemma 4 text model without a full FP32 allocation."""

    def __init__(self, model_dir, dtype, device, **kwargs):
        from accelerate import init_empty_weights
        from basal.engine import _safetensors_shards
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.initialization import no_init_weights

        self.dev = device
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.padding_side = "left"
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        cfg = AutoConfig.from_pretrained(model_dir)
        # As in upstream load_u1a16_compact, keep non-persistent buffers real.
        # Constructing the embedding scale in BF16 would round sqrt(hidden).
        with init_empty_weights(include_buffers=False), no_init_weights():
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        state = {}
        shards, index = _safetensors_shards(model_dir)
        for path in shards:
            shard = load_file(str(path), device="cpu")
            if (index is not None and shard.keys() != index[path]) or state.keys() & shard.keys():
                raise ValueError(f"inconsistent Cortex checkpoint shard {path.name}")
            state.update(shard)
        if (not cfg.tie_word_embeddings or "lm_head.weight" in state
                or any(t.dtype != torch.bfloat16 for t in state.values())):
            raise ValueError("expected BF16 Cortex weights with a tied head")
        # assign=True binds the original CPU tensors without copying them.
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
        self.model.load_state_dict(state, assign=True)
        self.model.eval()
        lm = self.model.model
        lm.embed_tokens.to(device, dtype=torch.float32)
        lm.norm.to(device, dtype=torch.float32)
        lm.rotary_emb.to(device, dtype=torch.float32)
        self.head = self.model.get_output_embeddings()
        self.head.weight = lm.embed_tokens.weight
        name = json.loads((model_dir / "basal.json").read_text())["name"]
        # Match EagerBackend before Server checks the resolved point against calibration.
        self.varloop = StreamedVarLoop(self.model, model_dir, name,
                                      num_passes=kwargs.get("varloop_passes"),
                                      exit_tau=kwargs.get("varloop_exit_tau"),
                                      contrast_omega=kwargs.get("varloop_contrast_omega"))
        if self.varloop.u1:
            self.resolved_quant = f"u1a16:{self.varloop.u1['spec']}"


class Codes(list):
    """One prompt's code IDs. These follow the row through sorting and early exits."""

    def __init__(self, ids, prompt):
        super().__init__(ids)
        self.prompt = prompt
        self.logits = None
        self.varloop = None


def capture_compact(graph):
    """Record the pass selected for each row and the batch shape seen by WorkSet."""
    from basal.varloop_graph_compact import VarLoopGemma4Graph

    if not isinstance(graph, VarLoopGemma4Graph) or graph.dev.type != "cuda" or graph.dtype != torch.bfloat16:
        raise RuntimeError("expected the upstream Cortex Compact CUDA BF16 graph")
    if graph.core_gate is None or graph.pass2_lora is None:
        raise RuntimeError("Cortex Compact reference requires the shipped CoreGateHead and pass-2 LoRA")
    forward = graph.forward_with_exit

    def capture(ids, ro, readout, lids, **kwargs):
        hidden, probs, passes = forward(ids, ro, readout, lids, **kwargs)
        # Upstream returns the final pass after the confidence guard. The
        # WorkSet threshold uses the padded length of this particular batch.
        for codes, count in zip(lids, passes.tolist(), strict=True):
            codes.varloop = dict(passes_used=count, mode=graph.last_exit_stats["mode"],
                                 batch_size=ids.shape[0], padded_len=ids.shape[1])
        return hidden, probs, passes

    graph.forward_with_exit = capture


def capture_logits(backend):
    """Observe the actual upstream CodeReadout before softmax, including the
    final cap. A later pass of the same row supersedes its provisional logits.
    The exporter submits one request at a time, with a single backend lane.
    """
    owner = backend.varloop or backend
    readout = owner._code_readout()
    owner._code_readout = lambda: readout
    logits = readout.logits

    if backend.KIND in ("eager", "edge"):
        # probs_each multiplies each prompt by its own code rows in code order.
        probs_each = readout.probs_each
        edge_codes = None
        if backend.KIND == "edge":
            # Edge copies Codes into plain lists after sorting prompts by length.
            # Keep the original objects for each chunk in exactly that order.
            chunks = backend._chunks

            def track_chunks(units):
                nonlocal edge_codes
                for indices in chunks(units):
                    edge_codes = [units[i][1][0] for i in indices]
                    yield indices

            backend._chunks = track_chunks

        def capture_each(h, lids):
            captured = []

            def capture(h, rows):
                z = logits(h, rows)
                captured.append(z)
                return z

            readout.logits = capture
            try:
                probs = probs_each(h, lids)
            finally:
                readout.logits = logits
            if edge_codes is not None:
                if edge_codes != lids:
                    raise RuntimeError("Edge readout codes disagree with the current chunk")
                lids = edge_codes
            for codes, z in zip(lids, captured, strict=True):
                codes.logits = z.tolist()
            return probs

        readout.probs_each = capture_each
    else:
        # GraphBackend multiplies by a sorted union of code rows. Its rows()
        # also supplies the column selection for each prompt, including padding.
        rows = readout.rows
        selection = None
        graph = getattr(backend, "varloop_graph", None)
        lens = (graph is not None and graph.num_passes > 1 and graph.exit_tau is not None
                and getattr(graph, "core_gate", None) is None)
        first = None

        def select(lids):
            nonlocal selection, first
            weights, cols, pad = rows(lids)
            selection = lids, cols, pad
            first = None
            return weights, cols, pad

        def capture(h, weights):
            nonlocal first
            z = logits(h, weights)
            lids, cols, pad = selection
            # Coda Lens reuses the full code matrix for just the rows that need a
            # deeper pass. Reproduce the upstream row selection before gathering.
            if lens and first is None:
                first = z
            elif lens and len(z) != len(lids):
                confidence = readout.probs_of(first, cols, pad).max(dim=-1).values
                idx = needs_deep(confidence, graph.exit_tau).nonzero(as_tuple=True)[0]
                lids = [lids[i] for i in idx.tolist()]
                cols = cols[idx]
            if len(z) != len(lids):
                raise RuntimeError("unexpected upstream readout row count")
            for codes, row in zip(lids, z.gather(1, cols).tolist(), strict=True):
                codes.logits = row[:len(codes)]
            return z

        readout.rows = select
        readout.logits = capture


class ExportServer(server.Server):
    def code_ids(self, prompt, k):
        ids = super().code_ids(prompt, k)
        return Codes(ids, prompt) if ids is not None else None

    async def ask_media(self, qs, branches, m):
        # Server.ask_media renders and defangs with self.tok. Capture the
        # processor-expanded token rows passed to the actual Gemma forward.
        g4 = self.backend.g4
        hidden = g4.hidden

        def capture(groups, **kwargs):
            ids, = groups
            for branch in branches:
                n = len(branch[4])
                branch[3][:] = ids[:n]
                for code, row in zip(branch[4], ids[:n], strict=True):
                    code.prompt = self.tok.decode(row, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                ids = ids[n:]
            return hidden(groups, **kwargs)

        g4.hidden = capture
        try:
            return await super().ask_media(qs, branches, m)
        finally:
            g4.hidden = hidden

    async def assemble(self, body, qs, branches, outs, *args, **kwargs):
        self.items.extend(self.readouts(qs, branches, outs))
        return await super().assemble(body, qs, branches, outs, *args, **kwargs)

    def readouts(self, qs, branches, outs):
        # Physical attention is per row. The record limit includes all rows
        # of this request. pack_meta describes only the logical option trie.
        flags = iter(two_way_rows([ids for b in branches for ids in b[3]], self.two_way))
        for (i, bi, perms, ids, codes), probs in zip(branches, outs, strict=True):
            q = qs[i]
            multi = q["type"] == "multi" or q.get("multi")
            kind = "noul" if multi else q.get("base", q["type"])
            question, options = q["branches"][bi]
            orders = []
            for perm, row, code, p in zip(perms, ids, codes, probs, strict=True):
                if code.logits is None or not np.allclose(softmax(code.logits), p, rtol=0, atol=2e-6):
                    raise RuntimeError(f"captured logits disagree with upstream probabilities for {q['name']}")
                order = dict(perm=perm, prompt=code.prompt, input_ids=row, letter_ids=code,
                             letter_logits=code.logits, probs=p, two_way=next(flags))
                if code.varloop is not None:
                    order["varloop"] = code.varloop
                orders.append(order)
            yield dict(name=f"{q['name']}#{bi}" if multi else q["name"],
                       type="noul" if multi else q["type"], keys=["true", "false"] if multi else q["keys"],
                       options=options, lang=q["lang"], state_text=q["state"], question_text=question,
                       orders=orders, pack=pack_meta(ids), p_avg=self.order_mean(perms, probs).tolist(),
                       temperature=server.temperature(self.cal_of(q), kind, len(options)),
                       p_cal=self.canonical(kind, perms, probs, q))


async def bench(srv, index, source, line, item):
    state, question = text_of(item["state"]), text_of(item["question"])
    options = list(map(text_of, item["options"]))
    q = dict(name=str(index), type=item.get("type", "choice"), state=state,
             question=question, options=options, keys=list(range(len(options))),
             lang=lang_of(state + question), branches=[(question, options)])
    srv.prepare([q])
    qs, branches, outs, *_ = await srv.ask_text({}, [q], None, None)
    rec, = srv.readouts(qs, branches, outs)
    return dict(rec, index=index, source=source, line=line, id=item.get("id"), gold=item.get("gold"),
                dataset=item.get("dataset"), state=state, question=question,
                argmax_avg=int(np.argmax(rec["p_avg"])), argmax_cal=int(np.argmax(rec["p_cal"])))


def cases(args, name):
    if args.no_system_one:
        return []
    if args.cases_only or args.exact_cases:
        return [json.loads(line.replace('"MODEL"', json.dumps(name)))
                for line in args.cases.read_text().splitlines() if line.strip()]
    return system_one_cases(args.cases, name)


async def export(srv, args):
    if args.device == "cuda" and getattr(srv.backend, "u1a16_compact", False):
        # CUDA's current device is thread-local. Record completion events for
        # asynchronous host reads on the same GPU as the Compact graph.
        from concurrent.futures import ThreadPoolExecutor

        device = srv.backend.varloop_graph.dev
        pool = ThreadPoolExecutor(initializer=torch.cuda.set_device, initargs=(device,))
        asyncio.get_running_loop().set_default_executor(pool)
    worker = asyncio.create_task(srv.worker())
    try:
        with (args.out / "bench.jsonl").open("w") as f:
            rows = [] if args.cases_only else bench_items(args.n, args.questions)
            for i, row in enumerate(rows):
                rec = await bench(srv, i, *row)
                print(json.dumps(rec, ensure_ascii=False, allow_nan=False), file=f, flush=True)
                print(f"bench {i + 1}/{len(rows)}", flush=True)
        with (args.out / "systemone.jsonl").open("w") as f:
            for case in cases(args, srv.name):
                req = dict(case["request"], model=srv.name)
                source = case.get("source")
                rec = dict(id=case["id"], source=Path(source).name if source else None, request=req)
                srv.items = []
                try:
                    rec["upstream_answer"] = await srv.decide(req)
                    rec["items"] = srv.items
                except RequestError as e:
                    rec.update(items=[], upstream_error=f"{type(e).__name__}: {e}")
                print(json.dumps(rec, ensure_ascii=False, allow_nan=False), file=f, flush=True)
                print(f"systemone {case['id']}: {rec.get('upstream_error', 'ok')}", flush=True)
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


def revision():
    supported = ("3.0.5", "3.0.6", "3.0.7")
    if Path(basal.__file__).resolve().parent != UPSTREAM / "basal" or basal.__version__ not in supported:
        raise SystemExit(f"BASAL_UPSTREAM must point to a supported source tree ({', '.join(supported)})")
    if (UPSTREAM / ".git").exists():
        rev = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
        return rev, "git"
    if rev := os.environ.get("BASAL_UPSTREAM_REVISION"):
        return rev, "BASAL_UPSTREAM_REVISION"
    raise SystemExit("BASAL_UPSTREAM_REVISION is required for a copy without .git")


def build_server(args):
    md = args.model
    meta = json.loads((md / "basal.json").read_text())
    if not model_two_way(md) or meta.get("prefix_bidir") or meta.get("dual"):
        raise SystemExit("expected a two-way checkpoint without a prefix reading")
    model_type = json.loads((md / "config.json").read_text())["model_type"]
    llama = model_type == "llama"
    name = meta["name"]
    if name in ("basal-cortex-1.0-max-compact", "basal-cortex-1.0-expert-compact") and basal.__version__ == "3.0.5":
        raise SystemExit(f"{name} requires upstream 3.0.6 or 3.0.7")
    packed = is_u1a16_compact(md)
    if packed or name.endswith("-compact"):
        # Without the physical marker the HF loader could initialise missing
        # dense weights. GraphBackend selects varloop_graph_compact itself.
        if not packed or not (md / "varloop.json").is_file():
            raise SystemExit("Cortex Compact requires physical_compact metadata and varloop.json")
        # GraphBackend clears the FP8 override for physical weights, but the
        # server may still select CALIBRATION.fp8.json. Keep 3.0.5 replays intact.
        if basal.__version__ != "3.0.5" and args.mode not in ("fast", "fast-nocompile"):
            raise SystemExit("Cortex Compact reference requires --mode fast or fast-nocompile on CUDA with BF16")
    argv = ["--model", str(md), "--name", name, "--mode", args.mode, "--orders", args.orders, "--stall-s", "off"]
    # Let the upstream server parser validate tau and omega. Both zero and "off"
    # are explicit overrides, distinct from an omitted option.
    varloop = []
    for flag in ("varloop-passes", "varloop-exit-tau", "varloop-contrast-omega"):
        value = getattr(args, flag.replace("-", "_"), None)
        if value is not None:
            varloop.append(f"--{flag}={value}")
    controller = has_v6v7_controller(md)
    if controller and args.mode == "eager":
        raise SystemExit("V6/V7 controllers require an upstream CUDA graph mode")
    if controller or varloop or args.cortex_stream_fp32:
        if (model_type not in ("gemma4_text", "gemma4_unified_text") or not (md / "varloop.json").is_file()
                or not name.startswith("basal-cortex-1.0-") or meta.get("option_isolation") or args.media):
            raise SystemExit("VarLoop requires Cortex 1.0 Gemma 4 text inputs without media")
        argv += varloop
    if args.mode in ("edge", "int8") or args.table_offload != "off":
        if basal.__version__ != "3.0.7" or name not in ("basal-omni-2.0-nano", "basal-omni-2.0-mini"):
            raise SystemExit("Edge, W8A16 and table offload require upstream 3.0.7 and Omni 2.0 Nano or Mini")
    if args.mode == "edge":
        argv += ["--gguf", str(args.gguf), "--edge-device", args.device, "--edge-threads", str(args.edge_threads),
                 "--edge-gpu-mb", str(args.edge_gpu_mb), "--edge-batch-tokens", str(args.edge_batch_tokens)]
        return ExportServer(server.parser().parse_args(argv))
    if args.mode == "int8" and (name != "basal-omni-2.0-mini" or args.table_offload == "off"):
        raise SystemExit("W8A16 reference requires Omni 2.0 Mini with --table-offload on or auto")
    if args.table_offload != "off":
        argv += ["--table-offload", args.table_offload]
    argv += ["--device", args.device, "--dtype", args.dtype]
    if args.media:
        argv += ["--media", "on"]
    if args.mode != "eager":
        if llama:
            argv += ["--llama-graph", "on"]
        return ExportServer(server.parser().parse_args(argv))
    edge = name in EDGE_CACHES
    if (md / "u1a16_gauge_meta.json").exists() and not edge:
        raise SystemExit("eager does not support this U1 checkpoint; use --mode fast on CUDA for Compact")
    if edge and not args.cortex_stream_fp32:
        raise SystemExit("upstream eager ignores the Edge U1 cache; use --cortex-stream-fp32 or a CUDA graph mode")
    if args.cortex_stream_fp32:
        # An explicit file makes upstream retain temperatures but reject
        # thresholds certified only for the FP8 engine.
        if edge:
            argv += ["--calibration", str(server.calibration_file(md, "graph", quant="fp8"))]
        argv += ["--eager-forward", "basal"]
        backend = StreamedCortexBackend
    elif not llama:
        return ExportServer(server.parser().parse_args(argv + ["--eager-forward", "basal"]))
    else:
        if args.media or (md / "varloop.json").exists() or meta.get("bidir_layers") is not None:
            raise SystemExit("the eager Llama adaptation covers only text Bielik with every layer two-way")
        cal = "CALIBRATION.llamagraph.o2.json" if args.orders == "2" else "CALIBRATION.llamagraph.json"
        # Preserve the upstream warning and threshold policy for calibration fitted
        # on LlamaGraph when using it with an adapted eager forward.
        argv += ["--calibration", str(md / cal)]
        backend = BielikBackend
    server.EagerBackend = backend
    try:
        return ExportServer(server.parser().parse_args(argv))
    finally:
        server.EagerBackend = EagerBackend


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    device = ap.add_mutually_exclusive_group()
    device.add_argument("--device", choices=["cpu", "cuda"])
    device.add_argument("--edge-device", choices=["auto", "cpu", "cuda", "metal", "vulkan"])
    ap.add_argument("--mode", choices=["eager", "fast", "fast-nocompile", "fp8", "edge", "int8"], default="eager")
    ap.add_argument("--gguf", type=Path, help="local GGUF weights for --mode edge")
    ap.add_argument("--edge-threads", type=int, default=0)
    ap.add_argument("--edge-gpu-mb", type=int, default=0)
    ap.add_argument("--edge-batch-tokens", type=int, default=8192)
    ap.add_argument("--table-offload", choices=["off", "on", "auto"], default="off")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"])
    ap.add_argument("--cortex-stream-fp32", action="store_true",
                    help="eager Cortex FP32 on CPU or CUDA, one layer at a time; decode the shipped Edge U1 cache")
    ap.add_argument("--varloop-passes", type=int, choices=range(1, 5), help="Cortex Core passes")
    ap.add_argument("--varloop-exit-tau", metavar="TAU", help="Cortex early exit threshold in [0, 1] or off")
    ap.add_argument("--varloop-contrast-omega", metavar="OMEGA", help="finite nonnegative Cortex LoopCD strength")
    ap.add_argument("--orders", choices=["1", "2"], default="1")
    ap.add_argument("--media", action="store_true", help="enable upstream eager Omni media requests")
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--cases", type=Path)
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--exact-cases", action="store_true", help="use only the specified cases alongside bench")
    how.add_argument("--cases-only", action="store_true", help="use only the specified cases and skip bench")
    how.add_argument("--no-system-one", action="store_true", help="export bench only")
    ap.add_argument("--n", type=int, help="bench items (default: 44, or all of --questions)")
    a = ap.parse_args()
    if (a.cases_only or a.exact_cases) and not a.cases:
        ap.error("--cases-only/--exact-cases requires --cases")
    if (a.no_system_one and a.cases) or (a.cases_only and a.questions):
        ap.error("conflicting bench and System One options")
    if a.n is not None and a.n < 1:
        ap.error("--n must be positive")
    if a.n is None and not a.questions:
        a.n = 44
    if a.mode == "edge":
        if not a.gguf or not a.gguf.is_file() or a.media or a.dtype or a.table_offload != "off":
            ap.error("Edge requires a local --gguf, text inputs and no --dtype or --table-offload")
        # ctypes would silently truncate out-of-range integers at the Edge ABI.
        if not (0 <= a.edge_threads < 2**31 and 0 <= a.edge_gpu_mb < 2**63 and 0 < a.edge_batch_tokens < 2**31):
            ap.error("Edge needs nonnegative int32 threads, nonnegative int64 MiB and a positive int32 token limit")
        a.device = a.edge_device or a.device or "cpu"
        a.dtype = "GGUF"
    else:
        if a.gguf or a.edge_device or a.edge_threads or a.edge_gpu_mb or a.edge_batch_tokens != 8192:
            ap.error("--gguf and --edge-* require --mode edge")
        a.device = a.device or "cuda"
        a.dtype = a.dtype or ("float32" if a.mode == "eager" else "bfloat16")
        if a.mode == "eager" and a.table_offload != "off":
            ap.error("--table-offload requires a CUDA graph reference")
    if a.cortex_stream_fp32 and (a.mode != "eager" or a.dtype != "float32" or a.media):
        ap.error("--cortex-stream-fp32 requires --mode eager --dtype float32 and text inputs")
    if a.mode not in ("eager", "edge") and (a.device != "cuda" or a.dtype != "bfloat16" or a.media):
        ap.error("graph reference requires --device cuda --dtype bfloat16 and text inputs")
    rev, provenance = revision()
    if a.out.exists():
        ap.error(f"{a.out} already exists")
    if a.dtype == "float32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    srv = build_server(a)
    be = srv.backend
    if a.mode == "int8" and srv.quant != "int8_w8a16":
        raise SystemExit("W8A16 requires active table offload. Use --table-offload on.")
    if a.dtype == "float32" and any(p.is_floating_point() and p.dtype != torch.float32 for p in be.model.parameters()):
        raise RuntimeError("FP32 reference contains non-FP32 parameters")
    compact = basal.__version__ != "3.0.5" and getattr(be, "u1a16_compact", False)
    if compact:
        capture_compact(be.varloop_graph)
    capture_logits(be)
    a.out.mkdir(parents=True, exist_ok=False)
    try:
        asyncio.run(export(srv, a))
    finally:
        if a.mode == "edge":
            be.close()
    warning = server.without_local_paths(srv.cal_unvalidated, (a.model,)) if srv.cal_unvalidated else None
    execution = dict(mode=a.mode, forward_device=a.device, backend=type(be).__name__,
                     forward="adapted HF Llama eager with upstream two_way_rows" if isinstance(be, BielikBackend)
                     else "unmodified upstream forward", two_way=srv.two_way, varloop=be.varloop_resolved(),
                     quant=srv.quant, matmul_precision=torch.get_float32_matmul_precision(),
                     cuda_tf32_allowed=torch.backends.cuda.matmul.allow_tf32,
                     cudnn_tf32_allowed=torch.backends.cudnn.allow_tf32)
    if a.mode == "edge":
        from basal.edge import numerics

        execution.update(forward_device=be.edge_device, edge_threads=be.edge_threads, edge=numerics(be.device_desc),
                         edge_batch_tokens=be.max_batch_tokens, gguf=a.gguf.name, gguf_sha256=sha256(a.gguf))
    if a.table_offload != "off":
        execution.update(table_offload=be.table_offload)
    if compact:
        graph = be.varloop_graph
        execution.update(forward="basal.varloop_graph_compact.VarLoopGemma4Graph", forward_device=str(graph.dev),
                         token_budget=be.TOKEN_BUDGET, chunk_long=graph.chunk_long,
                         workset_min_len=graph.rt_cfg.workset_min_len)
    if isinstance(be, StreamedCortexBackend):
        execution.update(forward="adapted upstream eager VarLoopForward with FP32 layer streaming",
                         master_weights="CPU BF16 with shipped U1 overrides" if be.varloop.u1 else "CPU BF16",
                         layer_streaming=True, u1_cache=be.varloop.u1, fp8_experts=False)
    manifest = dict(tool=Path(__file__).name, exporter_sha256=sha256(__file__),
                    upstream_revision=rev, upstream_revision_source=provenance, upstream_version=basal.__version__,
                    model=srv.name, model_revision=srv.revision, model_content=srv.model_content,
                    dtype=a.dtype, reference_execution=execution, prompt_format=srv.fmt, orders=a.orders, media=a.media,
                    calibration=srv.cal, calibration_file=srv.cal_file.name if srv.cal_file else None,
                    calibration_unvalidated=warning, versions=versions(), elapsed_s=time.monotonic() - start,
                    files={p.name: sha256(p) for p in a.model.iterdir() if p.name in (
                        "config.json", "basal.json", "varloop.json", "tokenizer.json", "tokenizer_config.json",
                        "chat_template.jinja", "processor_config.json", "u1a16_gauge_meta.json",
                        "core_gate_head.json", "pass2_lora.json", V6_CTRL_FILE, V7_CTRL_FILE) or p == srv.cal_file})
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

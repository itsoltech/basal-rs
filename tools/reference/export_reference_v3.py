"""Export Basal 3.0.5 readouts for basal compare. Set BASAL_UPSTREAM to the
checkout (and BASAL_UPSTREAM_REVISION for a copy without .git). --out must be new.

Eager Omni and Cortex use upstream forwards. Eager Bielik is a quality reference
adapted to Hugging Face Llama with an explicit two-way mask. Use --mode fast or
fast-nocompile on CUDA for the upstream LlamaGraph forward and compact Cortex.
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
from basal.engine import EagerBackend, two_way_rows
from basal.prompt import RequestError, lang_of, model_two_way
from basal.request import text_of
from export_reference import bench_items, sha256, softmax, system_one_cases, versions
from export_reference_v2 import pack_meta


class BielikBackend(EagerBackend):
    """3.0.5 has no eager two-way Llama. Keep its tokenizer and code readout."""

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


class Codes(list):
    """One prompt's code IDs. These follow the row through sorting and early exits."""

    def __init__(self, ids, prompt):
        super().__init__(ids)
        self.prompt = prompt
        self.logits = None


def capture_logits(backend):
    """Observe the actual upstream CodeReadout before softmax, including the
    final cap. A later pass of the same row supersedes its provisional logits.
    The exporter submits one request at a time, with a single backend lane.
    """
    owner = backend.varloop or backend
    readout = owner._code_readout()
    owner._code_readout = lambda: readout
    logits = readout.logits

    if backend.KIND == "eager":
        # probs_each multiplies each prompt by its own code rows in code order.
        probs_each = readout.probs_each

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
            for codes, z in zip(lids, captured, strict=True):
                codes.logits = z.tolist()
            return probs

        readout.probs_each = capture_each
    else:
        # GraphBackend multiplies by a sorted union of code rows. Its rows()
        # also supplies the column selection for each prompt, including padding.
        rows = readout.rows
        selection = None

        def select(lids):
            nonlocal selection
            weights, cols, pad = rows(lids)
            selection = lids, cols
            return weights, cols, pad

        def capture(h, weights):
            z = logits(h, weights)
            lids, cols = selection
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
                orders.append(dict(perm=perm, prompt=code.prompt, input_ids=row, letter_ids=code,
                                   letter_logits=code.logits, probs=p, two_way=next(flags)))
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
    if Path(basal.__file__).resolve().parent != UPSTREAM / "basal" or basal.__version__ != "3.0.5":
        raise SystemExit("BASAL_UPSTREAM must point to the 3.0.5 source tree")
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
    llama = json.loads((md / "config.json").read_text())["model_type"] == "llama"
    argv = ["--model", str(md), "--name", meta["name"], "--mode", args.mode, "--device", args.device,
            "--dtype", args.dtype, "--orders", args.orders, "--stall-s", "off"]
    if args.media:
        argv += ["--media", "on"]
    if args.mode != "eager":
        if llama:
            argv += ["--llama-graph", "on"]
        return ExportServer(server.parser().parse_args(argv))
    if not llama:
        return ExportServer(server.parser().parse_args(argv + ["--eager-forward", "basal"]))
    if args.media or (md / "varloop.json").exists() or meta.get("bidir_layers") is not None:
        raise SystemExit("the eager Llama adaptation covers only text Bielik with every layer two-way")
    cal = "CALIBRATION.llamagraph.o2.json" if args.orders == "2" else "CALIBRATION.llamagraph.json"
    # Preserve the upstream warning and threshold policy for calibration fitted
    # on LlamaGraph when using it with an adapted eager forward.
    argv += ["--calibration", str(md / cal)]
    server.EagerBackend = BielikBackend
    try:
        return ExportServer(server.parser().parse_args(argv))
    finally:
        server.EagerBackend = EagerBackend


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--mode", choices=["eager", "fast", "fast-nocompile", "fp8"], default="eager")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"])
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
    a.dtype = a.dtype or ("float32" if a.mode == "eager" else "bfloat16")
    if a.mode != "eager" and (a.device != "cuda" or a.dtype != "bfloat16" or a.media):
        ap.error("graph reference requires --device cuda --dtype bfloat16 and text inputs")
    rev, provenance = revision()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.dtype == "float32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    srv = build_server(a)
    be = srv.backend
    if a.dtype == "float32" and any(p.is_floating_point() and p.dtype != torch.float32 for p in be.model.parameters()):
        raise RuntimeError("FP32 reference contains non-FP32 parameters")
    capture_logits(be)
    asyncio.run(export(srv, a))
    warning = server.without_local_paths(srv.cal_unvalidated, (a.model,)) if srv.cal_unvalidated else None
    execution = dict(mode=a.mode, forward_device=a.device, backend=type(be).__name__,
                     forward="adapted HF Llama eager with upstream two_way_rows" if isinstance(be, BielikBackend)
                     else "unmodified upstream forward", two_way=srv.two_way, varloop=be.varloop_resolved(),
                     quant=srv.quant, matmul_precision=torch.get_float32_matmul_precision(),
                     cuda_tf32_allowed=torch.backends.cuda.matmul.allow_tf32,
                     cudnn_tf32_allowed=torch.backends.cudnn.allow_tf32)
    manifest = dict(tool=Path(__file__).name, exporter_sha256=sha256(__file__),
                    upstream_revision=rev, upstream_revision_source=provenance, upstream_version=basal.__version__,
                    model=srv.name, model_revision=srv.revision, model_content=srv.model_content,
                    dtype=a.dtype, reference_execution=execution, prompt_format=srv.fmt, orders=a.orders, media=a.media,
                    calibration=srv.cal, calibration_file=srv.cal_file.name if srv.cal_file else None,
                    calibration_unvalidated=warning, versions=versions(), elapsed_s=time.monotonic() - start,
                    files={p.name: sha256(p) for p in a.model.iterdir() if p.name in (
                        "config.json", "basal.json", "varloop.json", "tokenizer.json", "tokenizer_config.json",
                        "chat_template.jinja", "processor_config.json", "u1a16_gauge_meta.json",
                        "core_gate_head.json", "pass2_lora.json") or p == srv.cal_file})
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

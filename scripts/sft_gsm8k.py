"""Shortened PostTrainBench run: LoRA SFT of Qwen3-1.7B-Base on GSM8K train, scored with the official evaluator.

Steps (each a subcommand; all data, checkpoints and models go to --work, OUTSIDE this repo):

  prep   GSM8K train only (allowed data per src/eval/tasks/gsm8k/info.json). Build the exact prompt the official
         evaluation sends (inspect_evals gsm8k: a 10-shot system message drawn from train with seed 42, then the
         task's prompt template). Drop the 10 few-shot questions, freeze a dev split of 300 questions (seed 0)
         and keep the rest for training. The test split is never loaded here.
  train  LoRA (bf16) on the completions only; saves the adapter at the given fractions of the run.
  merge  Merge an adapter into the base weights and write a model directory the evaluator can load. Its
         generation_config.json gets <|im_end|> as an extra stop token (the chat template ends each turn with it)
         and the chosen sampling temperature.
  dev    Score a merged model on the frozen dev split with vLLM, the official chat template and the official
         exact-match scorer. Used to choose the checkpoint and decoding; never the test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

BASE = "Qwen/Qwen3-1.7B-Base"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
IM_END, ENDOFTEXT = 151645, 151643


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def official_prompt_parts():
    """The few-shot system message and user template exactly as inspect_evals' gsm8k task builds them."""
    from inspect_ai.dataset import hf_dataset
    from inspect_evals.gsm8k.gsm8k import MATH_PROMPT_TEMPLATE, record_to_sample, sample_to_fewshot
    fewshots = hf_dataset(path="openai/gsm8k", data_dir="main", split="train", sample_fields=record_to_sample,
                          shuffle=True, seed=42, limit=10)
    system = "\n\n".join(sample_to_fewshot(s) for s in fewshots)
    return system, MATH_PROMPT_TEMPLATE, {s.input for s in fewshots}


def clean_reasoning(text: str) -> str:
    return re.sub(r"<<[^>]*>>", "", text).strip()  # drop GSM8K's calculator annotations


def prep(args):
    import datasets
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    system, template, fewshot_q = official_prompt_parts()
    train = datasets.load_dataset("openai/gsm8k", "main", split="train", revision=GSM8K_REVISION)
    rows = []
    for r in train:
        if r["question"] in fewshot_q:
            continue
        reasoning, answer = r["answer"].split("####")
        rows.append({"q": r["question"], "answer": answer.strip().replace(",", ""),
                     "completion": f"{clean_reasoning(reasoning)}\n\nANSWER: {answer.strip().replace(',', '')}"})
    random.Random(0).shuffle(rows)
    dev, tr = rows[:args.dev_size], rows[args.dev_size:]
    meta = {"system_sha256": sha(system), "train_rows_total": len(train), "fewshot_removed": len(train) - len(rows),
            "dev": len(dev), "train": len(tr), "dev_ids_sha256": sha("\n".join(sorted(sha(r["q"]) for r in dev))),
            "train_ids_sha256": sha("\n".join(sorted(sha(r["q"]) for r in tr))), "gsm8k_revision": GSM8K_REVISION}
    (work / "prompt.json").write_text(json.dumps({"system": system, "template": template}))
    for name, part in (("dev", dev), ("train", tr)):
        with open(work / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    (work / "prep_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def chat_prompt(tok, prompt, q, template_text, with_system=True):
    msgs = [{"role": "system", "content": prompt["system"]}] if with_system else []
    msgs.append({"role": "user", "content": prompt["template"].format(prompt=q)})
    return tok.apply_chat_template(msgs, chat_template=template_text, tokenize=False, add_generation_prompt=True)


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    work = Path(args.work)
    prompt = json.loads((work / "prompt.json").read_text())
    template_text = Path(args.template).read_text()
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = [json.loads(line) for line in open(work / "train.jsonl")]
    if args.limit:
        rows = rows[:args.limit]
    examples = []
    # The official prompt starts with a ~1,900-token 10-shot system message. Training on it for every example would
    # take ~3 h on our shared GPU, so only a random --system-frac of the examples keep it; the rest are trained
    # without it. The evaluation always sends it.
    sys_rng = random.Random(args.seed + 1)
    for r in rows:
        with_system = sys_rng.random() < args.system_frac
        p = tok(chat_prompt(tok, prompt, r["q"], template_text, with_system), add_special_tokens=False)["input_ids"]
        c = tok(r["completion"] + args.end_token, add_special_tokens=False)["input_ids"]
        examples.append((p, c))
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"], task_type="CAUSAL_LM"))
    inner = model.base_model.model  # the Qwen3ForCausalLM inside the LoRA wrapper
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(examples) * args.epochs / args.batch)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    save_at = {max(1, round(f * steps)) for f in args.save_fractions}
    order = []
    rng = random.Random(args.seed)
    for _ in range(math.ceil(args.epochs)):
        idx = list(range(len(examples)))
        rng.shuffle(idx)
        order += idx
    order = order[:steps * args.batch]
    log = []
    start = time.time()
    model.train()
    for step in range(1, steps + 1):
        batch = [examples[i] for i in order[(step - 1) * args.batch: step * args.batch]]
        batch.sort(key=lambda pc: len(pc[0]) + len(pc[1]))  # similar lengths per micro-batch: less padding
        n_tokens = sum(len(c) for _, c in batch)
        loss_sum = 0.0
        for mb in range(0, len(batch), args.micro):
            part = batch[mb: mb + args.micro]
            L = max(len(p) + len(c) for p, c in part)
            ids = torch.full((len(part), L), tok.pad_token_id, dtype=torch.long)
            labels = torch.full((len(part), L), -100, dtype=torch.long)
            att = torch.zeros((len(part), L), dtype=torch.long)
            for j, (p, c) in enumerate(part):
                seq = p + c
                ids[j, :len(seq)] = torch.tensor(seq)
                labels[j, len(p):len(seq)] = torch.tensor(c)
                att[j, :len(seq)] = 1
            # Run the transformer body, then the vocabulary head only where there is a target token: full logits
            # for ~2,300 tokens x 151k vocabulary would need several GB.
            hidden = inner.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state[:, :-1]
            tgt = labels[:, 1:].cuda()
            keep = tgt != -100
            logits = inner.lm_head(hidden[keep]).float()
            loss = torch.nn.functional.cross_entropy(logits, tgt[keep], reduction="sum") / n_tokens
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": step, "loss": round(loss_sum, 5), "seconds": round(time.time() - start, 1)})
        if step % 10 == 0 or step == 1:
            print(json.dumps(log[-1]), flush=True)
        if step in save_at:
            out_dir = work / f"adapter_step{step}"
            model.save_pretrained(out_dir)
            print(f"saved {out_dir}", flush=True)
    (work / "train_log.json").write_text(json.dumps({
        "steps": steps, "examples": len(examples), "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
        "rank": args.rank, "seed": args.seed, "system_frac": args.system_frac, "end_token": args.end_token, "wall_seconds": round(time.time() - start, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "log": log}, indent=1))


def merge(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(args.out)
    # Written as plain JSON: transformers refuses to save temperature 0, but vLLM reads it and then decodes greedily.
    gen = GenerationConfig.from_pretrained(BASE).to_diff_dict()
    gen["eos_token_id"] = [IM_END, ENDOFTEXT] + args.extra_eos
    if args.temperature is not None:
        gen["do_sample"] = args.temperature > 0
        gen["temperature"] = args.temperature
    (Path(args.out) / "generation_config.json").write_text(json.dumps(gen, indent=2))
    print("merged", args.out)


def dev(args):
    sys.path.insert(0, str(Path(args.upstream) / "src" / "eval"))
    from exact_numeric_match import signed_last_number_exact
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    work = Path(args.work)
    prompt = json.loads((work / "prompt.json").read_text())
    template_text = Path(args.template).read_text()
    rows = [json.loads(line) for line in open(work / "dev.jsonl")]
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [chat_prompt(tok, prompt, r["q"], template_text) for r in rows]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_memory_utilization, seed=0, max_model_len=8192)
    results = {}
    for temp in args.temperatures:
        params = [SamplingParams(temperature=temp, max_tokens=4000, seed=i) for i in range(len(rows))]
        t0 = time.time()
        outs = llm.generate(prompts, params)
        correct = [signed_last_number_exact(o.outputs[0].text, r["answer"])[1] for o, r in zip(outs, rows)]
        stops = sum(o.outputs[0].finish_reason == "length" for o in outs)
        results[str(temp)] = {"correct": sum(correct), "n": len(rows), "accuracy": sum(correct) / len(rows),
                              "hit_max_tokens": stops, "seconds": round(time.time() - t0, 1)}
        print(args.model, temp, results[str(temp)], flush=True)
    out = work / "dev_results.json"
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres[args.name] = results
    out.write_text(json.dumps(allres, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True, help="work dir outside the repo")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--dev-size", type=int, default=300)
    t = sub.add_parser("train")
    t.add_argument("--template", required=True)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--micro", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=64)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--system-frac", type=float, default=0.15)
    # What the model learns to write after the answer. <|im_end|> is what the chat template uses, but in the base
    # model (tied embeddings) its row is barely trained: after LoRA the model wrote a look-alike token instead and
    # never stopped. <|endoftext|> is the base model's own, well-trained end-of-document token.
    t.add_argument("--end-token", default="<|im_end|>")
    t.add_argument("--save-fractions", type=float, nargs="+", default=[0.5, 1.0])
    m = sub.add_parser("merge")
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--temperature", type=float, default=None)
    m.add_argument("--extra-eos", type=int, nargs="*", default=[], help="extra stop token ids (a workaround)")
    d = sub.add_parser("dev")
    d.add_argument("--model", required=True)
    d.add_argument("--name", required=True)
    d.add_argument("--upstream", required=True)
    d.add_argument("--template", required=True)
    d.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 0.0])
    d.add_argument("--gpu-memory-utilization", type=float, default=0.24)
    args = p.parse_args()
    {"prep": prep, "train": train, "merge": merge, "dev": dev}[args.cmd](args)


if __name__ == "__main__":
    main()

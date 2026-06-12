# V4 PLAN — Open-model scaling ladder on rented GPUs (runbook + budget)

Author: Claude. Date: 2026-06-12. Goal: extend the four-stage mechanism study
(encode -> route -> discard -> reroute) up the open-model scale ladder, with the API frontier
(Opus 4.8) as a later behavioral anchor.

## Ladder
| rung | model alias | params | hardware | status |
|---|---|---|---|---|
| 1 | smolvlm2-2.2b | 2.2B | local 3080 | DONE (v1-v3) |
| 2 | qwen2.5-vl-3b | 3B | local 3080 | DONE (v1-v3) |
| 3 | `qwen3-vl-8b` | 8B dense | 1x H100/A100 80GB | session 1 |
| 4 | `qwen3-vl-30b-a3b` (or `qwen3-vl-32b`) | 30B MoE / 32B dense | 1x H100/A100 80GB | session 1 |
| 5 | `qwen3-vl-235b-fp8` | 235B-A22B MoE (FP8) | 4x H100 80GB, `MAR_DEVICE_MAP=auto` | session 2 |
| 6 | anthropic:claude-opus-4-8 | API | none | after ladder (behavior only) |

Per rung (one command, `cloud/run_rung.sh <alias>`): smoke -> 6-primitive battery -> trust
dose-response + cue-conflict -> axis4 formats -> layer x position probes -> LoRA reroute + transfer.
235B: run with `--skip-lora` first; LoRA at 235B is the only engineering-risk item.

## Where to rent
- **RunPod (recommended first)**: per-minute billing, Community Cloud H100 SXM 80GB ~$1.99/hr
  (spot ~$1.25), 4x H100 pods available, PyTorch template, web terminal + SSH, easy file transfer
  (`runpodctl send/receive`). Top up $25-50 credit.
- **Vast.ai (cheapest)**: marketplace; A100 80GB from ~$0.7-1.2/hr, 5090s ~$0.8-1.2/hr when listed.
  Filter by reliability >99%, >=200 Mbps down. Slightly more fiddly.
- Lambda/others: fine but pricier or capacity-constrained. Serverless (Together/DeepInfra) canNOT
  run probes/LoRA — behavior only; keep as fallback.

## Pod spec
- Session 1: 1x H100 80GB OR 1x A100 80GB (identical commands; bf16 runs natively on Ampere;
  ~1.5-2x slower but cheaper per hour -> same $12-16 budget). If both are out: a 48GB card
  (L40S / A6000) also works — 8B as-is, 30B-A3B via 4-bit. Container disk >= 150 GB,
  PyTorch 2.x CUDA 12.x template.
- Session 2: 4x H100 80GB (SXM), container disk >= 450 GB (FP8 weights ~240 GB + HF cache).
  NOTE: the FP8 build needs Hopper. On A100s use an AWQ/GPTQ INT4 build of 235B (~125 GB,
  Ampere-compatible) on 3-4x A100 instead — add the alias before that session.
- No persistent volume needed (data regenerates from seeds; results are small). Avoid paying for
  storage between sessions.

## Step-by-step
1. Local prep: zip the repo WITHOUT output/vlm/cache and data (regenerates): code + docs + cloud/.
2. Create pod -> open web terminal.
3. Upload zip (runpodctl receive, or `scp`, or private git clone). `unzip`, `cd measure_and_render`.
4. `sed -i 's/\r$//' cloud/*.sh` (Windows line endings), then `bash cloud/setup_pod.sh`
   (installs deps, regenerates all data/manifests deterministically, prints GPU inventory).
5. `bash cloud/run_rung.sh qwen3-vl-8b` (smoke test runs first and fails fast on garbage output —
   the lesson from the corrupted local 7B).
6. `bash cloud/run_rung.sh qwen3-vl-30b-a3b`
7. Pack results: `zip -r results_session1.zip output/vlm models/qlora_angle_* cloud/log_*` ->
   `runpodctl send results_session1.zip` (run the printed receive command locally).
8. **TERMINATE the pod** (not stop — stopped pods still bill storage).
9. Locally: unzip over the repo; figures/comparisons regenerate from the merged CSVs.
10. Session 2 (235B): same flow on 4x H100; `MAR_DEVICE_MAP=auto bash cloud/run_rung.sh
    qwen3-vl-235b-fp8 --skip-lora`. If time/VRAM allow, attempt LoRA afterwards.

## Budget (on-demand RunPod community rates)
| item | hardware | time | cost |
|---|---|---|---|
| Session 1: rungs 3+4 full stack | 1x H100 @ $1.99/hr | 6-8 h (incl. ~40 GB downloads) | **$12-16** |
| Session 2: rung 5 behavior+probes | 4x H100 @ ~$8/hr | 3.5-5 h (incl. ~240 GB download) | **$28-40** |
| Session 2 optional: 235B LoRA | same pod | +2-3 h | +$16-24 |
| mistakes/retry buffer | — | — | $5-10 |
| **Total ladder** | | | **~$45-70** (~$60-90 with 235B LoRA) |
Spot/interruptible cuts ~35-50% (safe for behavior thanks to the response cache — interruptions
resume for free; use on-demand for LoRA). Vast.ai A100s can halve session 1.

## Pitfalls (learned the hard way)
- ALWAYS smoke-test 3 samples before a long run (corrupted-weights/garbage-output lesson).
- The response cache key ignores code: clear `output/vlm/cache/<model>` after generation-code changes.
- `MAR_DEVICE_MAP=auto` is for sharding across GPUs; never let it CPU-offload (watch the setup
  printout: if weights exceed total VRAM, generation degrades to garbage rather than erroring).
- Qwen3-VL needs recent transformers (setup script upgrades it); verify exact HF repo ids with
  `huggingface_hub` if a 404 appears (names per QwenLM/Qwen3-VL GitHub).
- Terminate, don't stop. Check the billing page before logging off.

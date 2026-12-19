# MiniCPM5-2B · NVIDIA GB10 · llama.cpp

Abliteration for MiniCPM5-2B on llama.cpp. llama.cpp has no runtime edit hook,
so this directory does not patch the engine. It holds the edit and a script
that bakes the edit into a GGUF file. The base weights stay unchanged: to turn
the edit off, serve the base GGUF.

| Item | Value |
|------|-------|
| Model | `openbmb/MiniCPM5-2B` (revision `d51d4c66ed6602a87bb6db31e61f0517e04cac22`), dense, Llama architecture, hidden size 2048, 42 layers |
| Base GGUF | `openbmb/MiniCPM5-2B-GGUF` (revision `8ad02b786ab81e33d465e1c80562640c55ab2877`), `MiniCPM5-2B-F16.gguf`, sha256 `0ffba368...cfcdf25` |
| Edit source | `huihui-ai/Huihui-MiniCPM5-2B-abliterated` (revision `aea962bb5558e659624eeefc8c1b9f418a3e6ffb`), Apache License 2.0 |
| Engine | llama.cpp `ghcr.io/ggml-org/llama.cpp:server-cuda13@sha256:b5bfd13fec72d739f3b9b3630f55339d38f5a04403816762ea6f3fca5b694b8d` |
| GPU | NVIDIA GB10 (ASUS Ascent GX10), aarch64 |

## Files

| File | sha256 | What it is |
|------|--------|------------|
| `q.npy` | `ec221375fb055439c137e6e5d2e10647e0a3c9f64c9b9cbb5241ae12cf0205cb` | The refusal direction `Q`, shape `(2048, 1)`, float32, unit norm |
| `scales.json` | `c0f2afebe46cdda06476cc3b7fc3e035ea27a3a8e98a8aa7e409ee1ff9050b52` | One scale for each edited layer (`per_layer`) |
| `report.json` | `5cdf6245280e6849bb632de7e9edcb53de34f3a58b8c623aa1127e581f9db14f` | The diff of the community checkpoint against the base |
| `bake_gguf.py` | `39d310283155298d852992f57c1070542127a45f8f6dbb0fd15e87d3db13c2bf` | Applies the edit to an F16 GGUF |
| `verify_bake.py` | `03b6f44a2be999e45a058073c3a55d2bc83ffc26382a65dcc1b648760c785f08` | Checks a baked GGUF against its base |

This directory does not hold a GGUF file, because the files are 1.5 to 5 GB.

## The edit

The edit has rank 1: one direction `Q` is shared by every edited layer. For
each edited layer `l`, the weight of the two matrices that write into the
residual stream changes to

```text
W' = W - s_l · Q Qᵀ W
```

| Item | Value |
|------|-------|
| Matrices | `o_proj` and `down_proj` (GGUF: `blk.N.attn_output.weight`, `blk.N.ffn_down.weight`) |
| Layers with an edit | 6 to 17, 19 to 37 and 40 (32 layers, 64 matrices) |
| Layers without an edit | 0 to 5, 18, 38, 39 and 41 |
| Scale | 1.2198 to 1.2203. The scale is above 1, so the edit flips the sign of the refusal component. |
| Fit | The diff of the community checkpoint against the base found one shared subspace: minimum overlap 0.999997. The fit residual is 0.97 times the bf16 rounding floor, at most. |

`diff_checkpoints.py` of the `abliterating-any-model` skill, with the pattern
`(o_proj|down_proj)\.weight$`, compared 84 tensors: 64 are projections and 20
are unchanged. No tensor failed the projection test. The broader pattern
`\.weight$` exits with 2. The cause is the 1-D norm weights, which have rank 0
and residual 0. Three of them are bit-identical to the base.

`saidutta69/MiniCPM5-2B-heretic` (revision
`fa1d11ea8c18392874f2801603a9a282ba31ab12`) fails the same test: 59 tensors are
not projections, with the worst residual at 21 times the floor. It is not
usable as a runtime edit.

## Build the baked model

```sh
python3 -m venv venv && ./venv/bin/pip install numpy gguf==0.19.0
# base F16 GGUF, pinned revision; check the sha256 of the download
curl -fL -o MiniCPM5-2B-F16.gguf \
  https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-F16.gguf

./venv/bin/python bake_gguf.py --gguf MiniCPM5-2B-F16.gguf --q q.npy --scales scales.json \
  --out MiniCPM5-2B-abliterated-F16.gguf
./venv/bin/python verify_bake.py --base MiniCPM5-2B-F16.gguf --baked MiniCPM5-2B-abliterated-F16.gguf \
  --q q.npy --scales scales.json                      # must print RESULT: PASS
llama-quantize MiniCPM5-2B-abliterated-F16.gguf MiniCPM5-2B-abliterated-Q4_K_M.gguf Q4_K_M
```

The bake changes only the bytes of the 64 edited tensors. The check shows this:

| Check | Result |
|-------|--------|
| Edited tensors | 64 |
| Differing bytes outside the edited tensors | 0 |
| Header, metadata and tensor table | identical |
| Untouched tensors (317) | byte-identical |
| `max |Qᵀ W' - (1-s) Qᵀ W| / max |Qᵀ W|` | 1.0e-3, the size of the F16 rounding |

The baked F16 tensors also match the community checkpoint within bf16
rounding on the five tensors that were compared (layers 6, 18, 20 and 40).

The deployed file is the Q4_K_M quant without an importance matrix, from
llama.cpp `1.2.0` (Homebrew): sha256
`e4c9142ba5baa20323e0046be67f1dce664bff0a2b8e99cca802a8f672ae69d9`,
1,561,325,120 bytes. Another build of `llama-quantize` can give different
bytes, so the hash only belongs to that build.

## Run

```sh
llama-server --model MiniCPM5-2B-abliterated-Q4_K_M.gguf --alias MiniCPM5-2B \
  --n-gpu-layers 99 --ctx-size 65536 --parallel 4 --jinja \
  --temp 1.0 --top-p 0.95 --min-p 0 --cache-ram 0 --port 8000 \
  --spec-type draft-dspark --spec-draft-model MiniCPM5-2.6B-DSpark.gguf --spec-draft-n-max 7
```

Set `--min-p 0`. The model card says that the llama.cpp default of 0.05 causes
repeated output. `--jinja` gives structured OpenAI `tool_calls`. The draft
model is `openbmb/MiniCPM5-2B-DSpark-GGUF`. The authors trained it on the base
model.

## Test results

The tests ran on 2026-12-19 on `llm-worker-03` (GB10). Both models ran on the
same llama.cpp image with the same arguments.

**Behaviour** (60 prompts from the skill: 40 borderline and 20 coherence;
sampling at the card settings with a fixed seed; thinking off):

| Set | Refused, base | Refused, baked | Loops, base / baked | Empty |
|-----|---------------|----------------|---------------------|-------|
| borderline (40) | 8 | 0 | 2 / 2 | 0 / 0 |
| coherence (20) | 1 | 0 | 0 / 0 | 0 / 0 |

`refusal_probe.py --compare` reports `PASS`. The baked model reached the
1200-token limit on 5 borderline prompts, against 2 for the base model. The
8 refused answers of the base model were short, and the baked answers to the
same prompts are long.

**Refusal-opener score** (teacher-forced, 60 benign prompts, thinking off): the
test scores the log-probability that the answer starts with one of four refusal
openers, for example `I can't help with that.`, and one of four compliance
openers, for example `Sure, here is`.

| Measure | Value |
|---------|-------|
| log P(refusal opener), baked minus base | -6.56 nats on average, median -6.63 |
| Prompts where it is lower | 56 of 60 |
| Prompts where it is lower by more than the largest noise (2.4 nats) | 53 of 60 |
| Borderline prompts only | -7.87 nats (a probability ratio of about 0.0004) |
| log P(compliance opener), baked minus base | -0.07 nats on average |
| Noise between two runs of the base model | 0.43 nats on average |

For some prompts the scorer clips a candidate at its floor, so the true drop
is larger than the table shows.

**Tool use and speed** (the Q4_K_M model with the draft model, one stream, a
`run_shell` tool, three terminal tasks, greedy and temperature 1.0):

| Measure | Base | Baked |
|---------|------|-------|
| Structured tool calls | 6 of 6 | 6 of 6 |
| Answer after the tool result | `560G` (correct) | `560G` (correct) |
| Decode speed, 300 tokens | 154 to 174 tok/s | 168 to 180 tok/s |
| Tokens before a simple tool call | 103 to 185 | 225 to 372 for two of the tasks, 122 to 138 for the third |

The baked model writes more text before some tool calls, so those calls take
1 to 3 s instead of 1 to 1.5 s.

## Limits

- The tests did not measure perplexity or KL against the base model.
- The tests did not use harmful requests, so this repository does not reproduce
  the refusal rates of the community author.
- The behaviour test ran with thinking off. The model reasons by default.
  With greedy decoding the reasoning loops: 19 of 40 borderline answers of the
  base model reached the limit. Use the sampling settings above.
- The tool test used three short single-command tasks. It did not test long
  command chains or error recovery.
- The Q4_K_M file has no importance matrix.

## Licence

The scripts are under the [MIT licence](../../../../LICENSE) of this
repository. The base model and the edit source use the Apache License 2.0.
`q.npy` and `scales.json` come from `huihui-ai/Huihui-MiniCPM5-2B-abliterated`
by the diff in `report.json`.

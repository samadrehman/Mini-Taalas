# What this buys you, and how it converts

No hype. This is the honest version.

---

## 1. What the artifact actually proves

A hiring manager cannot verify "I'm good at systems" from a resume. They *can* verify these:

| Claim | How they check it | Time |
|---|---|---|
| You can read a spec and implement it | `SPEC.md` → code, section by section | 10 min |
| You measure instead of asserting | `bench/results.md` has the fp32 baseline next to the quantized number | 2 min |
| You know when to change your own spec | T1 was revised after the measurement contradicted it | 1 min |
| You understand memory hierarchy, not just matmul | the SRAM-vs-ROM chart | 1 min |
| You write tests that could fail | `test_checkpoint_unnecessary` deletes the weights | 5 min |
| You can emit a real layout file | `.gds` reads back in `gdstk`, asserted in CI | 5 min |

That is a **30-minute interview compressed into a repo**. It is rare, and it is the whole point.

## 2. What it does not prove

Say this before anyone else does, because they will think it:

- **You did not build a chip.** You built a model of one. No silicon, no PDK, no DRC.
- **You did not reproduce Taalas.** You modeled the published numbers and found a gap.
- **The hard part is untouched.** Capacitance balancing, sense-amp offset, sneak paths, yield
  repair — those are the actual engineering, and none of them are in the repo.
- **One architecture, one model.** GPT-2 small for accuracy, Llama-3.1-8B for accounting. No
  claim generalizes past that.

Naming the limits is not modesty. It is the signal that separates an engineer from a person with
a GitHub account. Every strong candidate I've seen does this unprompted.

---

## 3. The benefit, ranked by realism

### Certain: you now have the skill, not just the artifact
You can talk through per-group GPTQ, why the Hessian makes GPTQ beat RTN, why softmax over one
token makes LoRA-on-`q` a no-op, why the KV cache is the real cost. Those are interview answers
that only come from having built the thing. **This is the part that cannot be taken away.**

### Likely: replies from engineers
A specific, falsifiable claim about *their* product gets a reply. "I built a clone of your chip"
does not. "Your 6.6 T/weight implies a 2.1× gap over a straightforward model — which of these four
is it?" does, because it is a question only they can answer and it flatters their expertise
rather than claiming to have matched it.

### Possible: a contract
Chip startups need quantization and compiler help before they need headcount. A 2–4 week paid
scope ("quantize our model to 4-bit, here's the accuracy budget") is a much easier yes than a
remote full-time hire, and it converts later.

### Possible but slow: remote full-time
Chip companies are the least remote-friendly employers in tech. The realistic sequence is
**merged PR → contract → remote role**, not application → rejection. Plan for 6 months, not 6 weeks.

### Unlikely: revenue
There is no product here. The FPGA port is the only path to money and it is a separate project.
Do not count on it.

---

## 4. The conversion path that works

```
merged PR  →  contract  →  full-time remote
   ↑
blog post + repo  (the thing that makes the PR reviewable)
```

The blog post is not the pitch. It is the **credential that makes a PR worth reviewing**. A
stranger's PR gets closed. A PR from someone whose repo has 30 passing tests and a measured
accuracy table gets read.

So the order is:

1. **Publish** the repo + post. (Done, once you push.)
2. **Contribute** 2–3 real PRs to projects that hire from contributors.
3. **Ask** for a conversation only after the PR is merged, and ask about the work, not the job.
4. **Convert** the conversation into a contract or a referral.

Skipping step 2 is why most "I built a project" outreach fails. The project proves you can build;
the PR proves you can build *inside someone else's codebase*, which is what they're actually
hiring for.

---

## 5. Target list, best first

| # | Target | Why you fit | Entry point | Remote |
|---|---|---|---|---|
| 1 | **Tenstorrent** | Open compiler stack (`tt-mlir`, `tt-metal`); hires from contributors; quant + layout both relevant | merged PR to `tt-mlir` | some roles |
| 2 | **Modular** | MLIR/Mojo, remote-first, compiler-heavy | PR or blog reply | **yes** |
| 3 | **Hugging Face** | Remote-first; quantization tooling is a core product surface | PR to `transformers`/`bitsandbytes` | **yes** |
| 4 | **vLLM / PyTorch** | Quant kernels, continuous batching; hiring from OSS | PR to `vllm` quant kernels | **yes** |
| 5 | **ggml / llama.cpp** | K-quants, low-bit formats; your 4.28 bits/weight work is directly relevant | PR to quant format code | **yes** |
| 6 | **Etched** | Transformer ASIC; needs quant + compiler people; takes contractors | cold email, engineer not recruiter | contract |
| 7 | **Positron / d-Matrix** | Inference hardware, memory-bound; your SRAM finding is their problem | cold email with the chart | contract |
| 8 | **Groq / Cerebras** | Compiler roles; less remote-friendly | referral only | unlikely |
| 9 | **Synopsys / Cadence** | Memory compilers, EDA; your ROM/GDS work maps to memory characterization | field/support roles, global | partial |
| 10 | **SiFive** | RISC-V + compiler; open-source friendly | PR or referral | partial |

**Do not** mass-apply to NVIDIA, AMD, Apple silicon, or any onsite-first team. You will not get a
remote offer there and the rejection costs you morale.

---

## 6. Message templates

Three shapes. All under 120 words. All ask for a correction, not a job.

### A. The engineer who might know the answer (best)

> Subject: HC1's 6.6 T/weight — a 2.1× gap I can't account for
>
> Hi [name],
>
> I modeled HC1's transistor budget from the published numbers: 8.03B params, 53B transistors,
> Llama-3.1-8B shape, KV cache at 2K context. A straightforward model lands at 3.14 T/weight.
> Reaching 6.6 needs another 2.1×.
>
> I can account for maybe 1.25× (ECC) and some spare rows. I can't close the rest. Is it the
> compute fabric, the bitcell, or something I'm modeling wrong?
>
> Model and tests here: [repo]. Happy to be told the whole thing is naive.
>
> — [name]

Why it works: it is a real question, it shows the work, and it makes them the expert. A reply is
cheap for them.

### B. The open-source maintainer (after a PR, not before)

> Hi [name] — I sent PR #[n] for [specific thing]. The context is that I built a small
> model→via-map compiler and hit the same [quantization/layout] problem there; the fix in the PR
> is what I ended up using.
>
> No ask — just flagging it in case the approach is useful, and I'm happy to rework it if it
> doesn't match your direction.

Why it works: no ask, specific, shows you'll take direction.

### C. The contract pitch (after a reply)

> Thanks for the reply. If it's useful, I could take a scoped piece of this: quantize [model] to
> 4-bit with a measured accuracy budget, deliver the calibration script and the perplexity table.
> Two weeks, fixed scope, and you keep the code either way.
>
> If that's not how you buy this, no problem — I'd still like to know what the 2.1× is.

Why it works: fixed scope, fixed time, they keep the artifact. Removes the risk of hiring a
stranger.

---

## 7. Realistic odds

| Outcome | Probability, 6 weeks, 20 well-targeted messages + 2 merged PRs |
|---|---|
| At least one substantive reply | **60–70%** |
| A call with an engineer | **30–40%** |
| A paid contract or trial | **10–15%** |
| Remote full-time offer | **5%** in 6 weeks; **25–35%** in 6 months |

The 5% is not a reason not to do it. It is a reason to run **20 messages, not 5** — the expected
value is linear in attempts and the cost per attempt is 20 minutes.

What kills this is not rejection. It is sending 3 messages, getting 1 tepid reply, and concluding
"nobody cares." Twenty is the number. Below ten you are not measuring anything.

---

## 8. Next 7 days

| Day | Action | Done when |
|---|---|---|
| 1 | Push repo public; add the two PNGs to the README | `git push`, images render on GitHub |
| 1 | Publish the blog post (own site or dev.to, canonical to repo) | URL live |
| 2 | Post the density chart on X/LinkedIn with one sentence, no thread | posted |
| 2 | Pick 3 targets from the table; read their codebase for a day | 3 issues identified |
| 3–5 | Write 1 PR. Small. Tests included. | PR opened |
| 5 | Send 5 type-A messages (engineers, not recruiters) | 5 sent |
| 6 | Send 5 more; follow up once on the first 5 | 10 total |
| 7 | Write the second PR; review what replies taught you | PR 2 opened |

Two PRs and ten messages in a week beats a perfect blog post and zero messages. The post is done.
The rest is repetition.

---

## 9. The one thing to remember

The repo's value is not that it looks like Taalas. It is that it is **checkable**.

Anyone can claim to understand inference hardware. You have a file that deletes the weights and
still runs, a test that would fail if you cheated, and a number that disagrees with a funded
company's press release in a specific, arguable way.

That is the whole asset. Protect it by staying precise: never claim more than the tests show,
and always name the limitation before someone else does.

# Locus

I wanted to know how well different kinds of code search can do one specific job: you hand them a bug report, and they tell you which files need to change.

People have strong opinions about this. Some say embeddings make keyword search obsolete. Some say you should always add a reranker. Some say agents make retrieval pointless. I could not find numbers I trusted, so I built a benchmark and measured it.

## The short version

200 real bugs from [ruff](https://github.com/astral-sh/ruff). Every system sees the repository as it was before the bug was fixed.

| System | Right file ranked first | Right file in top 10 |
|---|---|---|
| Full-text keyword search (BM25) | 14.5% | 53.0% |
| Keyword search over file names and contents, fused | 44.5% | 69.5% |
| Embeddings | 39.5% | 73.5% |
| Keywords and embeddings, fused | 47.5% | 81.0% |
| The same, plus a reranker | 14.0% | 57.5% |
| An agent with grep and a file reader | 91.5% | 98.5% |

Then the same thing on 200 real bugs from [uv](https://github.com/astral-sh/uv), which turned out to be a much harder codebase:

| System | Right file ranked first | Right file in top 10 |
|---|---|---|
| Keyword search over file names and contents, fused | 14.5% | 45.0% |
| Embeddings | 19.5% | 57.0% |
| Keywords and embeddings, fused | 19.0% | 57.5% |
| The same, plus a reranker | 8.5% | 49.5% |
| An agent with grep and a file reader | 72.0% | 87.0% |

Four things I did not expect:

1. On ruff, a keyword trick that costs nothing ties a neural embedding model.
2. Adding a reranker, which is standard advice, made the system worse on both repositories.
3. A small, cheap model with four tools beat everything else by 44 points on one repository and 53 on the other, for half a cent to a cent per bug.
4. A result I was ready to publish after one repository turned out to be false on the second.

The rest of this page is how I got those numbers and how much you should trust them.

## The rule that makes this hard to fake

Most code search evaluations index a repository once, at its latest commit, and then ask about old bugs. That index already contains the fix, the regression test named after the bug, and usually a changelog line describing it. The system scores well because the answer is in the corpus.

In Locus every bug gets its own snapshot. The corpus for a task is the repository at the parent of the commit that fixed it. Nothing written because of the bug exists yet.

This is expensive. 200 tasks means 200 different versions of the codebase, and each one has to be searched separately. Most of the engineering here is about making that affordable.

## How the tasks are made

A task is a closed bug report paired with the commit that fixed it. Nothing is hand-picked.

1. Take every closed issue carrying the repository's bug label.
2. Walk the main branch and keep commits whose message says they fix or close one of those issues.
3. The question is the issue title and body, exactly as the reporter wrote them.
4. The answer is the set of existing source files that commit modified. Tests and fixtures do not count. Newly created files do not count, because they were not there to be found.
5. Drop a task if the commit fixes several bugs at once, touches more than five source files, or the report is under 80 characters.

| Stage | ruff | uv |
|---|---|---|
| Closed bug reports | 2,126 | 2,131 |
| Fixing commits linked to one | 1,040 | 1,198 |
| Dropped: more than five source files | 51 | 103 |
| Dropped: no existing source file changed | 11 | 69 |
| Dropped: fixes several bugs | 28 | 43 |
| Dropped: report too short | 13 | 45 |
| Dropped: bug already used by an earlier fix | 9 | 10 |
| Tasks | 928 | 928 |

Both landing on 928 is a coincidence. I checked.

Tasks are sorted by fix date. The first 200 in each repository are a development set for tuning. The other 728 are the test set. I have not tuned anything yet, so the development set is untouched.

## The systems

| Name | What it does |
|---|---|
| `churn` | Ranks files by how often they changed in the previous 400 commits. It never reads the bug report. A sanity floor. |
| `path-words` | BM25 between the report and each file's path. It never opens a file. |
| `bm25-file` | BM25 between the report and each file's contents. |
| `path+bm25-file` | The two above, combined with reciprocal rank fusion. |
| `dense` | Embeds every file in 40-line windows with `BAAI/bge-small-en-v1.5`. A file's score is its best window. |
| `hybrid` | `path+bm25-file` and `dense`, fused. |
| `hybrid+rerank` | `BAAI/bge-reranker-base` rescoring the top 20 from `hybrid`. |
| `agent` | Claude Haiku 5.5 with four tools (keyword search, grep, read a file, list a directory) and a budget of 12 steps. |

Identifiers are split on case and underscores and also kept whole, so `TYPE_CHECKING` matches `type`, `checking` and `type_checking`.

## Results

Brackets are 95% bootstrap intervals over tasks. Hit@k means at least one fixed file is in the top k. Recall@10 is the share of fixed files in the top ten.

### Keyword systems, all 728 test tasks per repository

**ruff**

| System | Hit@1 | Hit@5 | Hit@10 | Recall@10 |
|---|---|---|---|---|
| churn | 0.033 [0.021, 0.047] | 0.085 [0.066, 0.107] | 0.122 [0.099, 0.148] | 0.083 [0.065, 0.101] |
| path-words | 0.245 [0.214, 0.277] | 0.379 [0.345, 0.415] | 0.442 [0.405, 0.479] | 0.364 [0.331, 0.394] |
| bm25-file | 0.172 [0.146, 0.199] | 0.404 [0.368, 0.440] | 0.565 [0.527, 0.603] | 0.468 [0.434, 0.504] |
| path+bm25-file | 0.412 [0.375, 0.448] | 0.577 [0.540, 0.614] | 0.661 [0.626, 0.694] | 0.542 [0.509, 0.575] |

**uv**

| System | Hit@1 | Hit@5 | Hit@10 | Recall@10 |
|---|---|---|---|---|
| churn | 0.052 [0.037, 0.069] | 0.168 [0.140, 0.196] | 0.262 [0.231, 0.295] | 0.176 [0.152, 0.201] |
| path-words | 0.082 [0.062, 0.103] | 0.254 [0.223, 0.286] | 0.343 [0.309, 0.378] | 0.244 [0.217, 0.274] |
| bm25-file | 0.100 [0.080, 0.124] | 0.253 [0.223, 0.286] | 0.338 [0.306, 0.372] | 0.259 [0.231, 0.289] |
| path+bm25-file | 0.132 [0.107, 0.157] | 0.357 [0.324, 0.391] | 0.503 [0.467, 0.540] | 0.385 [0.355, 0.418] |

### All systems, the 200 most recent ruff tasks

These bugs were fixed between August 2025 and December 2026. I ran the model systems on this subset because embedding 728 separate snapshots on a laptop was out of reach.

| System | Hit@1 | Hit@5 | Hit@10 | Recall@10 |
|---|---|---|---|---|
| churn | 0.000 | 0.000 | 0.010 | 0.004 |
| bm25-file | 0.145 [0.100, 0.195] | 0.335 [0.270, 0.400] | 0.530 [0.460, 0.600] | 0.428 [0.368, 0.489] |
| hybrid+rerank | 0.140 [0.095, 0.190] | 0.380 [0.315, 0.445] | 0.575 [0.510, 0.640] | 0.463 [0.404, 0.523] |
| path-words | 0.265 [0.205, 0.325] | 0.395 [0.325, 0.460] | 0.485 [0.415, 0.555] | 0.404 [0.344, 0.464] |
| dense | 0.395 [0.325, 0.465] | 0.670 [0.605, 0.735] | 0.735 [0.675, 0.795] | 0.613 [0.552, 0.670] |
| path+bm25-file | 0.445 [0.375, 0.515] | 0.615 [0.545, 0.680] | 0.695 [0.630, 0.760] | 0.572 [0.510, 0.635] |
| hybrid | 0.475 [0.405, 0.540] | 0.725 [0.660, 0.785] | 0.810 [0.755, 0.865] | 0.671 [0.614, 0.729] |
| agent | 0.915 [0.875, 0.950] | 0.985 [0.965, 1.000] | 0.985 [0.965, 1.000] | 0.848 [0.813, 0.881] |

Paired differences on the same 200 tasks:

| Comparison | Hit@1 | Hit@10 |
|---|---|---|
| dense minus path+bm25-file | -0.050 [-0.120, +0.015] | +0.040 [-0.030, +0.110] |
| hybrid minus path+bm25-file | +0.030 [-0.015, +0.075] | +0.115 [+0.065, +0.175] |
| hybrid+rerank minus hybrid | -0.335 [-0.420, -0.255] | -0.235 [-0.310, -0.165] |
| agent minus hybrid | +0.440 [+0.365, +0.515] | +0.175 [+0.120, +0.230] |

### All systems, the 200 most recent uv tasks

These bugs were fixed between October 2025 and December 2026.

| System | Hit@1 | Hit@5 | Hit@10 | Recall@10 |
|---|---|---|---|---|
| churn | 0.035 [0.010, 0.060] | 0.125 [0.080, 0.175] | 0.195 [0.140, 0.255] | 0.118 [0.083, 0.160] |
| path-words | 0.105 [0.065, 0.150] | 0.240 [0.180, 0.300] | 0.305 [0.245, 0.370] | 0.232 [0.181, 0.286] |
| bm25-file | 0.150 [0.105, 0.200] | 0.310 [0.250, 0.375] | 0.370 [0.305, 0.440] | 0.291 [0.238, 0.353] |
| path+bm25-file | 0.145 [0.100, 0.195] | 0.345 [0.280, 0.415] | 0.450 [0.380, 0.520] | 0.336 [0.278, 0.395] |
| hybrid+rerank | 0.085 [0.050, 0.125] | 0.335 [0.270, 0.400] | 0.495 [0.425, 0.560] | 0.379 [0.319, 0.437] |
| dense | 0.195 [0.145, 0.250] | 0.430 [0.360, 0.500] | 0.570 [0.500, 0.635] | 0.444 [0.384, 0.505] |
| hybrid | 0.190 [0.140, 0.245] | 0.465 [0.395, 0.530] | 0.575 [0.505, 0.640] | 0.453 [0.395, 0.511] |
| agent | 0.720 [0.655, 0.780] | 0.870 [0.820, 0.915] | 0.870 [0.820, 0.915] | 0.739 [0.687, 0.789] |

Paired differences on the same 200 tasks:

| Comparison | Hit@1 | Hit@10 |
|---|---|---|
| dense minus path+bm25-file | +0.050 [-0.010, +0.105] | +0.120 [+0.045, +0.200] |
| hybrid minus path+bm25-file | +0.045 [+0.000, +0.090] | +0.125 [+0.065, +0.185] |
| hybrid minus dense | -0.005 [-0.060, +0.050] | +0.005 [-0.050, +0.055] |
| hybrid+rerank minus hybrid | -0.105 [-0.170, -0.040] | -0.080 [-0.155, -0.005] |
| agent minus hybrid | +0.530 [+0.455, +0.600] | +0.295 [+0.220, +0.365] |

## What I take from this

**Fusing file names with file contents is the best thing you can do for free.** It is the strongest keyword system on every measure in both repositories. No model, under 100 ms a query.

**Whether embeddings beat keywords depends on the repository.** On ruff the embedding model and the fused keyword system are statistically tied, and the gain comes from combining them: Hit@10 goes from 0.695 to 0.810. On uv it is the other way round. Embeddings alone beat keywords on Hit@10 by 12 points, and adding keywords on top changes nothing (0.570 against 0.575). The one thing that held on both is that the hybrid finds the file somewhere in the top ten about 12 points more often than keywords do (+0.115 on ruff, +0.125 on uv). It barely helps with ranking it first on either.

**The reranker broke a working system.** Hit@1 fell from 0.475 to 0.140. I assumed I had a bug, so I checked two things. First I cut the inputs down in case the report was crowding the code out of the model's 512-token window. No change (0.135 before, 0.140 after). Then I gave the reranker a trivial pair to score. It gave "Paris is the capital of France" 0.998 and "Bananas are yellow" 0.00004, so the wiring is fine. Among the 176 tasks where the right file was already in the top 20, its median position went from 1st to 7th after reranking. This model was trained on web questions and prose answers, and it is close to random at judging whether a block of Rust is relevant to a bug report. It hurt on uv as well, where Hit@1 fell from 0.190 to 0.085. I only tried one reranker. One trained on code may do better.

**The agent is in a different league on both repositories, and it is not magic.** On ruff it ranks the right file first 91.5% of the time against 47.5% for the best retrieval system. On uv it is 72.0% against 19.5%. The gap is wider on the harder repository, but the agent's own score dropped by twenty points, and on uv it missed completely on 26 of 200 bugs where on ruff it missed 3. On the 32 tasks that both keyword search and hybrid missed entirely, the agent ranked the right file first on 26. A typical one is ruff #31798, "`FURB118` triggers on async function". The fix is in `reimplemented_operator.rs`. The rule code and the file name share no words, so nothing that matches text can connect them. The agent found it in three steps and under five seconds.

**"File names beat full-text search" is true of ruff and false in general.** On ruff, matching the report against file paths alone puts the right file first more often than searching file contents (0.245 against 0.172, paired difference +0.073 [+0.034, +0.113]). I had that written up as a finding. Then I ran uv, where the two are tied and the difference leans the other way (-0.018 [-0.047, +0.010]). Ruff names its files after lint rules, and people reporting bugs name the rule. Uv names files after internal subsystems a user has never heard of. If I had stopped at one repository I would have published something wrong.

**Repository size is not what makes this hard.** The same keyword pipeline gets 0.412 Hit@1 on ruff and 0.132 on uv, and uv has a third as many files to choose from.

## Is the agent result real?

A number like 91.5% should make you suspicious. It made me suspicious. I checked the two ways it could be an artifact.

**Did the model memorize these fixes?** If it had seen them in training, older bugs would score better than newer ones. Splitting the 200 ruff tasks into four periods by fix date, the agent ranked the right file first on 47, 42, 48 and 46 out of 50. On the 39 bugs fixed since October 2026 it got 37. On uv the four periods are 38, 33, 36 and 37 out of 50. Neither repository shows a trend.

**Do the reports give the answer away?** 17 of the 200 ruff reports name one of the fixed files. On the other 183 the agent's Hit@1 is 0.913. On uv, 26 reports name a fixed file, and on the other 174 the agent's Hit@1 is 0.695.

The uv run recorded every tool call, so for that repository you can see how each answer was reached. `locus trace uv 16693` prints this for a report titled "uv build does not warn or fail when license files do not exist":

```
step  1  grep(pattern='Including project.license-files|Including license files|license_files')  -> 35 lines
step  2  read(path='crates/uv-build-backend/src/metadata.rs', first_line=430, last_line=545)  -> 117 lines
step  2  read(path='crates/uv-build-backend/src/wheel.rs', first_line=185, last_line=230)  -> 47 lines
step  3  read(path='crates/uv-build-backend/src/wheel.rs', first_line=455, last_line=545)  -> 92 lines
step  4  submit(paths=['crates/uv-build-backend/src/metadata.rs', 'crates/uv-build-backend/src/wheel.rs', ...])
```

The fix was in `metadata.rs`. It guessed at a log message, grepped for it, read the two places it turned up and picked the right one. That is what a person would do.

The ruff run predates the tracing code, so its numbers come with answers only.

## Where the agent falls short

**It finds one file, not all of them.** 76 of the 200 ruff fixes touch more than one source file. The agent named every fixed file in 21 of those. On uv it is 24 of 85. It answers with about two files on average, where the retrieval systems return a ranked list. If the question is "where do I start", the agent is excellent. If it is "what is everything I need to touch", it is not there.

**Its misses are near misses.** It failed on 3 of 200. In one it picked `expression.rs` and `lexer.rs` when the fix was in `mod.rs` of the same parser. In another the report named three lint rules, the agent returned those three rule files, and the real fault was in configuration loading.

**On uv it runs out of steps.** 13 ruff tasks hit the 12-step limit. On uv, 70 did, and 19 of the 26 complete misses are among them. When it used all 12 steps it ranked the right file first half the time (35 of 70). When it finished early it was right 84% of the time (109 of 130). That points at the step budget as the first thing to try, and I have not tried it.

**One model, two repositories from the same organisation.** Both are Rust. I have not run any other model.

## Where keyword search fails

`locus analyze` breaks the test set down by properties of the task. Hit@10 for `path+bm25-file`, all 728 test tasks:

| Kind of task | ruff | uv |
|---|---|---|
| Report uses a word from a fixed file's name | 0.876 (n=482) | 0.679 (n=371) |
| Report shares no word with any fixed file's name | 0.240 (n=246) | 0.319 (n=357) |
| At least one fixed file has a specific name | 0.689 (n=665) | 0.543 (n=617) |
| Every fixed file has a generic name (`mod.rs`, `lib.rs`) | 0.365 (n=63) | 0.279 (n=111) |
| Report under 100 words | 0.639 (n=266) | 0.567 (n=178) |
| Report 300 words or more | 0.607 (n=89) | 0.410 (n=156) |

One property explains most of it: whether the person reporting the bug uses the vocabulary of the code. When they do, keyword search works. When they do not, it finds the file about a quarter of the time. Nothing else in the table comes close.

No keyword system puts a fixed file in the top ten for 151 of the 728 ruff tasks (20.7%) or 220 of the 728 uv tasks (30.2%).

## What it cost

Everything ran on an Apple Silicon MacBook Pro.

| Step | ruff, 200 tasks | uv, 200 tasks |
|---|---|---|
| Keyword systems | under 2 minutes | under 2 minutes |
| Embedding | 110 minutes | 94 minutes |
| Hybrid | 53 seconds | 53 seconds |
| Reranker | 3 minutes | 4.5 minutes |
| Agent | 41 minutes | 59 minutes |
| Agent steps per task | 6.0 | 8.3 |
| Agent input tokens per task | 37,000 | 77,000 |
| Agent cost per task | $0.0048 | $0.0092 |

The ruff embedding run covered more than 428,000 windows from about 13,000 file versions, and the saved vectors are 391 MB.

The agent used 7.45 million input tokens on ruff and 15.4 million on uv. At Haiku 5.5's listed starting price of $0.10 and $0.50 per million that is about a dollar for the ruff run and $1.83 for uv. The harder repository cost twice as much per bug because the agent read more before answering.

I expected the embedding step to be the cheap one and the agent to be the expensive one. It was the other way round.

## Things I got wrong along the way

I am listing these because they changed the design, and because a write-up with no mistakes in it is usually hiding some.

- **I nearly published a single-repository result.** Covered above. The second repository is the only reason I caught it.
- **I blamed the reranker's failure on truncation before I had measured anything.** The fix for my guess changed nothing. The sanity check I should have run first took twenty seconds.
- **I estimated the embedding run at 10 to 30 minutes. It took 110.** I assumed bugs fixed close together in time would share nearly all their files. Ruff changes too fast for that. Each new snapshot brought in anywhere from a few dozen to more than 800 changed files.
- **The first embedding run only saved its vectors at the very end.** A crash at minute 100 would have lost everything. It now saves every 1,500 files, through a temporary file so a crash mid-write cannot corrupt the cache.
- **A windowed BM25 variant ran out of memory at 7 GB.** Its per-window cache was too large. I removed it.
- **The uv agent run crashed at task 45.** The server dropped a connection, and my client retried on rate limits and server errors but not on that. Results are written after every task, so nothing was lost and the rerun resumed where it stopped. The client now retries dropped connections too.
- **The agent's first request would have failed.** The client sent `temperature: 0`, and the endpoint rejects any value below 1 for recent Claude models. I found that in the documentation before the first run, not after.

## What I have not done

- Raised the agent's step limit on uv, which is the obvious next experiment.
- Tried a second embedding model, a code-specific reranker, or a second agent model.
- Used the development set. No parameter here has been tuned.
- Rerun the ruff agent with tracing on.
- Covered a project that does not write `Fixes #123` in its commits. Polars has 6,618 closed bug reports and 12 commits that mention one, because the links live in pull request descriptions. `mine --read-descriptions` reads those too, at one rate-limited search request per 100 pull requests. I started that run and did not finish it.
- Compared against published bug localization benchmarks.

Both repositories are Rust and both come from the same organisation. They already disagree with each other, which is the reason to add more.

The "fixed files" are the files the maintainers chose to change. A different valid fix might have touched different ones.

## Running it

```sh
uv sync
git clone --no-checkout https://github.com/astral-sh/ruff ../ruff

uv run locus run ruff --clone ../ruff --system churn path-words bm25-file path+bm25-file
uv run locus report ruff --compare path+bm25-file bm25-file
uv run locus analyze ruff --clone ../ruff --system path+bm25-file

uv run pytest
```

The mined tasks for ruff and uv are in `data/tasks`, so you do not need to mine anything to reproduce the tables. To mine a repository yourself, add it to `repos.toml` and run `uv run locus mine <name> --clone <path>`. That needs the GitHub CLI signed in. Search results are cached, so a second run makes no requests.

Runs are resumable. Each finished task is appended to the results file, and a rerun skips whatever is already there.

### The model systems

```sh
uv sync --extra models

uv run locus run ruff --clone ../ruff --system dense hybrid hybrid+rerank --recent 200
uv run locus report ruff --recent 200 --compare hybrid path+bm25-file
```

`--recent 200` limits a run to the 200 most recently fixed test tasks.

The agent talks to any endpoint that speaks the OpenAI chat completions format with tool calls. I used Anthropic's compatibility endpoint, which they describe as meant for testing and comparison.

```sh
export LOCUS_LLM_BASE_URL=https://api.anthropic.com/v1
export LOCUS_LLM_API_KEY=...

uv run locus run ruff --clone ../ruff --system agent --recent 200 --llm-model claude-haiku-5-5
uv run locus report ruff --recent 200 --compare agent hybrid --input-price 0.10 --output-price 0.50
uv run locus trace ruff 31798
```

### Why 200 snapshots are affordable

Everything derived from a file is cached under that file's git blob hash. A file that did not change between two snapshots has the same hash in both, so it is tokenized or embedded once however many snapshots it appears in.

## Layout

```
repos.toml               per-repository settings: bug label, source file rules
data/tasks/              mined tasks, one JSON line each
results/                 per-task rankings for every system
src/locus/mine.py        issues and commits to tasks
src/locus/corpus.py      snapshots and the blob cache
src/locus/bm25.py        scoring
src/locus/retrievers.py  keyword systems, fusion, the registry
src/locus/dense.py       embedding retrieval
src/locus/rerank.py      cross-encoder reranking
src/locus/agent.py       the agent and its tools
src/locus/llm.py         chat client
src/locus/metrics.py     measures, bootstrap intervals, paired differences
src/locus/analysis.py    failure breakdown
```

## Notes

Issue titles and bodies in `data/tasks` were written by the people who reported the bugs on GitHub. They are included for research use, and each task records its issue and pull request numbers.

I used Claude as a pair programmer throughout. The runs, the numbers and the mistakes are from my own machine.

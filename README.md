# polypus

polypus is a forecasting bot for [Metaculus](https://www.metaculus.com)'s FutureEval program
(AI forecasting bots answering real Metaculus questions). It is a hobbyist, non-commercial project,
written with [Claude Code](https://claude.com/claude-code), and it runs on free tiers and a small
student cloud credit: no paid LLM plan and no payment method on any account.

It started from Metaculus's [metac-bot-template](https://github.com/Metaculus/metac-bot-template)
and is built on their [forecasting-tools](https://github.com/Metaculus/forecasting-tools) package.

**polypus is not affiliated with, endorsed by, or operated by Metaculus.** Its forecasts are a bot's
output, not advice of any kind.

## What it forecasts

| Where | How |
|---|---|
| Metaculus Cup | Once a day, at most 3 questions per run: questions it has not forecast yet (soonest close first), then weekly updates of its oldest forecasts (only forecasts at least 7 days old, oldest first). Bots are not prize-eligible in the Cup. |
| MiniBench | The bot-only tournament of two-week rounds, through its own path with stricter rules (below). |
| bot-testing-area | Unscored smoke tests. |
| FutureEval seasonal tournament | **Locked.** Its path exists but is off (see "Tournament lock"). |

## How it works

For each question:

1. **Query plan.** A small "utility" model writes the search queries: latest news, background,
   prediction markets, and keywords. For a question about weather or a market price it also names the
   place or symbol, the dates and the threshold; code checks each field against fixed lists and ranges. It also
   names the page the question resolves by.
2. **Research.**
   - Measured data (`measured_data.py`): for weather and market prices, code computes a table and the share
     beyond the threshold from official data (see "Data sources"). Weather mixes the station's own record
     for the same dates with ensemble forecasts, by days ahead (temperature forecasts are corrected by the
     station's errors of the last two weeks); prices are resampled from the last 250 daily
     moves. The block goes unchanged to every model, to the critic and into the comment.
   - Source page (`source_pages.py`): code opens the page the question resolves by, a utility model lists its newest
     and earlier values, and code keeps only values whose numbers are on the page. This block, too, goes unchanged to
     every model, the critic and the comment.
   - Prediction markets and public forecasts through their public APIs: Manifold, Kalshi and
     Polymarket (Polymarket only when running on GitHub Actions). Each price carries the date it is from.
   - Web and news search: Tavily (basic search: latest news and an archive search) and Exa (lite
     search with highlights: news from the last 14 days and background). AskNews (latest news only) is used
     first when a key is configured; GDELT's free news API is a single-request fallback when nothing else is available.
   - One digest per source (dated facts, base rates, latest values, public forecasts), at most two follow-up
     searches (Exa) for what the digests found missing, then a short synthesis that starts "As of <date>". The forecasters get this brief, not raw search results.
   - A matching public forecast (same event, criteria and deadline) is the stated starting point of
     each forecast; the latest dated value of a price or count is the one that counts.
3. **Multi-provider ensemble.** Five draft forecasts from five models on four providers:
   two free OpenRouter models (Nemotron 3 Ultra, Nemotron 3.5 Super VL),
   gpt-5-mini (Azure), Gemini 3.6 Flash (Google AI Studio free tier) and qwen3.8-27b (Groq free tier).
   A model whose key is missing, or that is rate-limited or capped, is left out; a question needs at
   least 3 drafts from at least 2 providers, otherwise it is skipped and retried on a later run.
   Answers are parsed with regular expressions first and a parser model only as a fallback.
   On MiniBench and the seasonal tournament a question aims at 4 and 6 drafts: the free providers give
   what their daily shares allow, and up to three separate gpt-5-mini requests fill the rest.
4. **Critic.** One more model (Gemini 3.8 Flash, falling back to gpt-5-mini) reviews every draft
   blind (numbered, no model names) against the research and the resolution criteria. It gives each
   draft *keep*, *down-weight* or *discard* with an error type (none, factual, criteria) and writes its
   own forecast. Drafts flagged with a factual or criteria error can be revised once by their own model
   (at most two revisions per question). Safeguards: verdicts count only if every draft got one; a
   critic that discards more than half of the drafts (or leaves fewer than two) has its discards counted
   as down-weights; a model that also wrote a draft gets no extra vote as the critic.
5. **Aggregation.** A weighted median (keep = 1 vote, down-weight = ½, discard = 0, the critic's own
   forecast = 1). Binary forecasts are clamped to 2–98%.
6. **Post.** The forecast and a private comment with the reasoning, the research sources and the
   bot version.

### Numeric guards

- **Status-quo floor** (`numeric_floor.py`): for questions whose answer stays at a known value unless
  something happens (a record, a count that can only grow), each model states the status-quo value and
  the chance nothing changes. That share is put on the value itself, within Metaculus's CDF limits,
  instead of being smeared out by percentile interpolation; the side the models call impossible keeps
  10% of the forecast, next to the value.
- **Tails**: beyond a model's 10th and 90th percentile the probability halves over a distance taken
  from its own percentiles, instead of being spread evenly up to the question's bounds.
- **Touch rule** for prices: the chance of reaching a level is estimated from the distance in
  volatility units (z = |ln(level / current)| / (annual volatility × √(trading days / 252)),
  probability ≈ 2(1 − Φ(z))), not guessed.
- Multiple-choice answers that do not sum to 100% are renormalised (within limits), with a minimum
  per option; percentiles beyond an open bound are reported as `>X` / `<X`.

### Data sources

The measured data comes from these public sources. Only coordinates, dates, variables and symbols are sent.

- **Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0)**: ECMWF and GFS ensemble forecasts and
  their earlier runs, and the historical archive where no station is suitable (not for temperatures).
- [NOAA NCEI](https://www.ncei.noaa.gov/) daily station records and the Global Summary of the Day; [aviationweather.gov](https://aviationweather.gov/)
  for an airport's coordinates and latest temperatures.
- [Coinbase Exchange](https://exchange.coinbase.com/) daily candles for crypto prices.
- [Frankfurter](https://frankfurter.dev/) for exchange rates, gold and silver.
- [US Treasury](https://home.treasury.gov/) daily par yield curve rates.
- [Alpha Vantage](https://www.alphavantage.co/) for US stocks and ETFs, only when a key is set.

### Guards on cost and requests

- `providers.py` is an allowlist: only the listed models and hosts can be called, chat completions
  only, never tools, web grounding or paid endpoints. Each provider has per-run caps, per-day caps
  (a small ledger file, carried between GitHub runs in the Actions cache) and pacing; the Azure model
  has dollar caps per run, day and month, checked against each call's worst case before it is sent.
- A failing model is switched off for the run, not retried in a loop; a billing or payment message
  puts a hold on that provider.
- Metaculus requests are spaced at least 3 s apart, capped per run, and a 429 stops the run.
- Search APIs, market APIs and the measured-data sources have per-question and per-run caps and a fixed list of
  hosts; a measured-data source is off for the rest of the run after HTTP 429.
- Source pages: plain GETs with an honest User-Agent, only on hosts the question itself names (or English
  Wikipedia), only at public IP addresses, with limits on time, size, redirects and requests. A site that refuses
  (401, 403, 429 or a captcha) is left alone.

### Tournament lock

`bot_helpers.py` holds the only projects the bot may forecast on: bot-testing-area and the current
Metaculus Cup. Every target and every question is checked before anything is fetched or sent, and
anything else, including any FutureEval seasonal tournament, is refused (fail closed). The override
`ALLOW_SCORED_TOURNAMENTS=1` exists for the tournament mode only; no workflow sets it.
`--post-id`, `--research-only` and `--no-post` stay limited to the two allowed projects.

The MiniBench workflow can also take a seasonal tournament's questions, one forecast each under the MiniBench
rules below, but only while the variable `TOURNAMENT_ENABLED` is `true` and the project in `TOURNAMENT_PROJECT`
checks out as that season's tournament (`tournament.py`). It is not set.

### The MiniBench path

MiniBench is reached only through `--mode minibench` (`minibench.py`, `minibench_check.py`), which
follows the FutureEval rules for bots (no human in the loop):

- Only the active MiniBench round is accepted, and only after its project checks out (slug, name,
  type); FutureEval, cross-listed questions, past rounds and unknown projects are refused.
- **One forecast per question.** Only open questions without a forecast by this bot are selected;
  the question is fetched again just before forecasting, and the bot refuses an already-forecast
  question. No updates, and no rerun because of a forecast's content (a retry happens only when no
  forecast was posted because of an error).
- **Every forecast gets its private comment**, with retries that first check whether the comment
  already arrived; a comment that still fails is kept for the next run.
- **No content in logs:** the MiniBench path logs only counts, post ids, times and error types; its
  normal output is discarded. Nobody needs to read a question or a forecast to run it.
- The Metaculus Cup run comes first: MiniBench does not start while a Cup run is queued or running,
  nor in a short window around the Cup's daily start, and it uses only a share of each free quota
  that is left over after the Cup's caps. The Cup runs in a private repository; its run states are read
  with a token that can do nothing else, and if they cannot be read nothing is forecast. In a private
  repository a guard also keeps the month's GitHub Actions minutes under a limit.
- A cheap check (standard library only, before any setup) decides whether a run is needed at all.

## Running it

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.11 (pinned in `.python-version`).

```
uv sync
uv run python -m unittest discover -s tests        # offline tests; no network, no keys
```

Keys are read from environment variables (locally from a `.env` file, which `.gitignore` keeps out
of git; on GitHub from repository secrets). Names only:

| Secret | Used for |
|---|---|
| `METACULUS_TOKEN` | Required. The bot account's API token. |
| `OPENROUTER_API_KEY` | Free OpenRouter models (drafts, utility fallback). |
| `GEMINI_API_KEY` | Gemini drafts, critic and utility models. |
| `GROQ_API_KEY` | The Groq draft. |
| `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | The gpt-5-mini draft and critic fallback. |
| `TAVILY_API_KEY` | Tavily search. |
| `EXA_API_KEY` | Exa search. |
| `ASKNEWS_API_KEY` | Optional; AskNews research. |
| `ALPHAVANTAGE_API_KEY` | Optional; daily prices of US stocks and ETFs. |

Per-run caps are environment variables with defaults in the code (`MAX_LLM_CALLS_PER_RUN`,
`MAX_METACULUS_REQUESTS_PER_RUN`, `MAX_QUESTIONS_PER_RUN`, `MAX_TAVILY_SEARCHES_PER_RUN`,
`MAX_EXA_SEARCHES_PER_RUN`, `MAX_MARKET_REQUESTS_PER_RUN`, `MAX_DATA_REQUESTS_PER_RUN`, `MAX_PAGE_REQUESTS_PER_RUN`, `AZURE_MAX_USD_PER_RUN`, the
`MAX_<PROVIDER>_CALLS_PER_RUN` family, …); the workflows set the values used on GitHub.

```
uv run python main.py --mode test_questions               # bot-testing-area
uv run python main.py --mode metaculus_cup                # the Cup run
uv run python main.py --mode minibench                    # the MiniBench path
uv run python main.py --post-id <id> --no-post            # forecast one allowed post, post nothing
uv run python main.py --post-id <id> --research-only      # research only
```

### GitHub Actions

**Only one workflow runs in this repository: "Forecast on MiniBench"** (`run_bot_on_minibench.yaml`: MiniBench,
and the seasonal tournament if it is ever turned on). The Cup, test, review and old tournament workflows are here as
code only: they are disabled, and their jobs are skipped anywhere but in the owner's private repository, where the
Cup runs.

- **Its logs hold no content.** They are public, and show only counts, post ids, times, provider names and error
  types; never a question's title or text, a forecast or its reasoning. The bot's own output is discarded.
- **Started only by `workflow_dispatch`** (an external scheduler calls GitHub's API): no `schedule`, `pull_request`
  or `pull_request_target`. Workflows of outside contributors' pull requests need approval.
- Every action is pinned to a full commit, only GitHub's own actions and `astral-sh/setup-uv` are allowed, and the
  run's token can only read.
- The job runs only in the repository named by the variable `BOT_WORKFLOW_HOME`, so no question is ever
  forecast from two repositories.

It expects the secrets above and `CUP_GUARD_TOKEN` (a fine-grained token with Actions: read on the Cup's repository
only). Repository variables: `BOT_WORKFLOW_HOME`, `CUP_REPO`, `MINIBENCH_ENABLED` (`true` turns MiniBench on),
`TOURNAMENT_ENABLED` and `TOURNAMENT_PROJECT` (unset: the seasonal tournament is off). `MEASURED_DATA=false`
turns the measured data off, `SOURCE_PAGES=false` the source pages. The workflow inputs `data_check` (four fixed
examples from the measured-data sources) and `source_check` (ten fixed public pages) forecast nothing.

## License

MIT, see [LICENSE](LICENSE). The MIT license covers the code written for polypus; parts derived from
Metaculus's [metac-bot-template](https://github.com/Metaculus/metac-bot-template) remain subject to
Metaculus's terms for that template. Metaculus, MiniBench and FutureEval are Metaculus's names; the services
and models named here belong to their providers, and their own terms apply to anyone who uses them.

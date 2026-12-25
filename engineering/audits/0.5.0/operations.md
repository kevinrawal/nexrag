# Runtime, adapters and evaluation

The SDK wires a single observer and evaluation runner into each engine. A normal query records individual stages, builds a result with per-stage timings and dispatches sampled evaluations. The client can return before the evaluation finishes. This separates response latency from quality measurement, but puts responsibility for the background work on the engine.

All paths below are relative to `src/nexrag/` at `ace73e1`. Observations use local Python 3.12 probes with synthetic inputs, fake model responses and in-process observers. No external model or collector was contacted.

## OPS-01 · P1 · Retries amplify provider failures

**Observed.** With OpenAI 2.38.0, a simulated HTTP 503 on every send caused **three HTTP attempts with zero configured retries** and **nine attempts with two retries**. The probe patched `httpx.Client.send` and suppressed retry sleeps. The outer loop repeats SDK calls and the client keeps its own retry policy. The timeout applies to individual calls, leaving the total latency unbounded by that setting. See [`adapters/llms/openai.py:74-97,134-160,186-221`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/llms/openai.py#L74-L97).

A second probe set Ollama retries to zero through the factory and got an adapter configured for two. Static inspection shows the sync path calls once, while async retries even HTTP status errors such as a 400. See [`_factory.py:761-770`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/_factory.py#L761-L770) and [`adapters/llms/ollama.py:70-84,132-152`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/llms/ollama.py#L70-L84).

**Release test.** Assert exact outbound attempt counts for 400, 429, 503, timeout and cancellation across supported sync and async adapters. Assign one retry owner per request, enforce a total deadline and prohibit replay after the first delivered token.

## OPS-02 · P1 · Invalid judge output can earn a perfect score

**Observed.** With a nonempty answer, judge responses of `unavailable`, `{}` and a claim with the string `"false"` in the support field all earned a successful faithfulness score of **1.0**. The parser converts missing JSON to an empty object, missing claims become an empty list and strings are tested for truthiness. Relevance without an embedder returned a successful **0.0** even with three valid generated questions. See [`evaluators/faithfulness.py:71-96,121-128`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/evaluators/faithfulness.py#L71-L96), [`evaluators/answer_relevance.py:62-85`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/evaluators/answer_relevance.py#L62-L85) and [`_factory.py:899-915`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/_factory.py#L899-L915).

**Release test.** Reject incomplete evaluator configurations at startup. Validate types, required keys and numeric ranges. Keep invalid, unavailable and inapplicable samples out of score aggregates, count them separately and block release comparisons below a minimum valid sample count. Include an explicit abstention case.

## OPS-03 · P1 · Evaluation work can accumulate or disappear

**Observed.** With concurrency set to one and a blocked evaluator, all 50 submitted async jobs remained pending after `shutdown(wait=True)`. In a second probe the synchronous entry point of `AsyncQueryPipeline` returned the answer but cancelled a sampled evaluator waiting for 10 ms. Each sample schedules a task before acquiring the semaphore. Shutdown joins only the thread pool, while the sync bridge closes its event loop on return. See [`core/observability/runner.py:61-68,86-117,149-151`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/observability/runner.py#L61-L68) and [`core/pipeline/async_query.py:126-136,664-672`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/async_query.py#L126-L136).

**Release test.** Bound pending samples and active workers separately. Pause the evaluator, overload the queue, and verify memory stays bounded. Count every accepted, completed, rejected, failed and cancelled sample. Exercise both entry points and drain or explicitly cancel work at close.

## OPS-04 · P1 · Blocking work enters the event loop

**Observed.** A fake model called by the input guard recorded a synchronous `generate()` on the running event loop during `arun()`. A slow moderation call can stall unrelated requests. See [`core/pipeline/async_query.py:218-224,249-251,272-278`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/async_query.py#L218-L224), [`core/guards/chain.py:58-67`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/guards/chain.py#L58-L67) and [`guards/model_guard.py:51-59`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/guards/model_guard.py#L51-L59).

**Release test.** Run concurrent queries with a slow guard and an independent heartbeat. Verify event-loop responsiveness, bounded offloading and cancellation. Keep the guard decision mandatory for protected requests.

## OPS-05 · P1 · Observer behavior changes the host and query outcome

**Observed.** In a fresh process the first default observer event changed the global trace provider. On OpenTelemetry SDK 1.42.1, `LogRecord` was unavailable at the imported path and a recording logger received zero calls with logs enabled. In a separate query, a custom observer raising `ValueError` aborted the call. The built-in observer suppresses internal failures while custom observer dispatch is unprotected. See [`observers/_otel_setup.py:49-58,217-271`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/observers/_otel_setup.py#L49-L58), [`observers/otel.py:117-148,342-378`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/observers/otel.py#L117-L148) and [`core/pipeline/query.py:646-677`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/query.py#L646-L677).

**Static review.** Failure events copy exception text into metadata. Trace and log handlers forward those values, potentially including sensitive provider details. Sanitize before dispatch to any observer. The logger provider is omitted from shutdown.

**Release test.** Run two engines under a host-configured provider. Verify host ownership, actual exported signal counts, redaction of synthetic sensitive fields and graceful handling of a failing optional sink. Close owned resources exactly once and keep injected clients usable.

## OPS-06 · P2 · Traces miss the pipeline span

**Observed.** A recorded sync query emitted a pipeline completion without a pipeline start. The observer needs a start to create a parent span. Stage spans can therefore lack their intended pipeline parent. See [`core/pipeline/query.py:149-170,628`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/query.py#L149-L170) and [`observers/otel.py:252-295`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/observers/otel.py#L252-L295).

**Release test.** Check one parent per invocation with paired terminal events on success, blocked requests, failures and cancellation. Test cache hits and early stream closure too.

## Redesign judgment

Retain the metric values, event vocabulary, provider response mappings and evaluator interfaces as starting points. Replace duplicated provider retry loops, detached evaluation dispatch and process-global telemetry setup. A shared execution layer should own deadlines, concurrency, resource cleanup and terminal events. Validate adapters with transport-level tests before advertising provider support.

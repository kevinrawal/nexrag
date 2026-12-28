# Indexed SQLite release decision

**Hold the release for a maintainer scope decision.** This review covers the integrated [candidate c1be0e9](https://github.com/kevinrawal/nexrag/commit/c1be0e9547737ea1624a441df003c734e4b9e0fa), after [the edit-visibility work](https://github.com/kevinrawal/nexrag/pull/151). It qualifies three claims separately.

| Proposed claim | Decision | Evidence |
| --- | --- | --- |
| Opt-in retrieval of current, ranked passages from public SQLite on one trusted host | **Go for retrieval only** | The installed wheel rejected stale reads, rebuilt after process exits and returned the current revision. The qualification workload was 10,000 passages. |
| Reliable abstention when the catalog cannot answer a question | **No-go** | Raw dense search returned neighbors on both unanswerable gate cases. The calibrated cutoff lost six answerable cases. All three indexed variants returned results for all four supplemental missing-fact questions. |
| Supported generated answers | **No-go** | The citation fixture deliberately supplied both supported and unsupported claims. The 2/5 supported fraction describes those inputs. End-to-end generated-answer quality remains unmeasured. |

The retrieval scope requires managed writes, a stable encoder identity, revision and dimension, and a catalog and sidecar on the same trusted local filesystem with working SQLite locks. Dense search can be unavailable from the first edit until a successful rebuild. Unfiltered FTS5 is available independently. Protected or multi-tenant access, general metadata filtering, distributed or network filesystems, direct SQL writes, hostile storage and power-loss durability are outside this decision. A region is a public selection filter. [Operator procedure](../../examples/sqlite_indexed_operations.md)

## Installed-wheel and CI evidence

The local run used Windows 11 build 26300, AMD Ryzen 5 5500U, CPython 3.12.1, SQLite 3.43.1, NumPy 2.4.6 and psutil 7.2.2. The locally built wheel reported 1.1.0 and SHA-256 `2bd60c5de7391f5f035db9c687c32a3d6a90f603f1dc2727088f3cb9684c18b5`. The rehearsal verified the installed module paths and candidate wheel origin.

The [original compatibility matrix](https://github.com/kevinrawal/nexrag/actions/runs/52104711925) passed all four package jobs for [#141](https://github.com/kevinrawal/nexrag/issues/141). The packaged source, project metadata, lockfile, README and license match between that run and the integrated SHA. The integrated matrix below independently checks the final checkout. All eight rehearsal phases also passed locally. Published 1.1.0 seeded the catalog and later updated and deleted the document. The indexed candidate rejected each stale generation. Rebuilds returned the revised passage and then an empty selection. Restoring the pre-edit SQLite backup, resetting the pointer and rebuilding recovered the original passage. The base wheel ran without NumPy.

The local SDK and storage suite passed **33 tests, zero skips**. The public SDK test interrupted an encoder during rebuild. The separate process demo exited during staging and publication, rejected stale edit/delete races, then rebuilt and returned only the recovered passage. A same-epoch interrupted republish preserved the valid generation. [SDK test](../../tests/unit/test_v1_indexed_sdk.py) · [Process demo](indexed_storage_demo.py)

| Integrated workflow job | OS and CPython | Result |
| --- | --- | --- |
| [Full qualification](https://github.com/kevinrawal/nexrag/actions/runs/52222266509/job/161490742092) | Ubuntu 26.04.1, 3.12.16 | 969 passed, zero skipped, 91.54% v1 coverage (90% gate). Lint, types, dependency audit and shared Redis admission passed. |
| [Package smoke](https://github.com/kevinrawal/nexrag/actions/runs/52222266509/job/161490742372) | Ubuntu 26.04.1, 3.12.16 | 89 base + 7 vector + 7 indexed, zero skips, eight rehearsal phases passed |
| [Package smoke](https://github.com/kevinrawal/nexrag/actions/runs/52222266509/job/161490742402) | Ubuntu 26.04.1, 3.13.18 | 89 + 7 + 7, zero skips, eight phases passed |
| [Package smoke](https://github.com/kevinrawal/nexrag/actions/runs/52222266509/job/161490742467) | Windows Server 2025 build 26100, 3.12.10 | 89 + 7 + 7, zero skips, eight phases passed |
| [Package smoke](https://github.com/kevinrawal/nexrag/actions/runs/52222266509/job/161490742554) | Intel macOS 15.8.3, 3.12.10 | 89 + 7 + 7, zero skips, eight phases passed |

The [workflow at the tested commit](https://github.com/kevinrawal/nexrag/blob/c1be0e9547737ea1624a441df003c734e4b9e0fa/.github/workflows/qualify-v1.yml) records the exact CI commands, services and matrix. The [workflow run](https://github.com/kevinrawal/nexrag/actions/runs/52222266509) contains the JUnit and dependency-audit artifact.

## Time from edit to visible revision

One fresh process per workload ran five managed edits over 384-dimensional fixture vectors, one passage per document. All five reads between edits raised `IndexUnavailable`. Both runs published a distinct generation, verified the fifth revision in a dense read, deferred cleanup under the read pin and pruned after it ended. Each warm p95 covers 48 queries. The first verified read includes the pin probe. Values are single-host observations, with other local qualification work overlapping part of the stress run. [Prior measurements and method](../../examples/sqlite_indexed_operations.md)

| Metric | 10,000 qualification | 100,000 stress only |
| --- | ---: | ---: |
| Five edit durations (ms) | 20.35, 12.36, 11.97, 9.93, 10.72 | 22.94, 11.91, 9.55, 10.15, 33.84 |
| First edit start through fifth edit (ms) | 107.10 | 125.75 |
| First edit start through verified read (ms) | 2,031.81 | 25,160.61 |
| Rebuild (ms) | 1,774.19 | 23,538.99 |
| Stage, including encoder (ms) | 1,659.63 | 20,079.09 |
| Encoder alone (ms) | 477.67 | 5,883.85 |
| Readback and membership / publish (ms) | 102.70 / 10.10 | 3,435.16 / 8.77 |
| First verified read / warm p95 (ms) | 149.28 / 12.65 | 1,494.98 / 36.28 |
| Process sampled peak RSS (decimal MB, 5 ms sampler) | 115.5 | 620.8 |
| Catalog and sidecars before edits / before cleanup / after cleanup (decimal MB) | 22.1 / 37.5 / 22.1 | 222.6 / 376.2 / 222.6 |

The 100,000-passage run measures rebuild cost and overlapping generations under stress. A supported capacity ceiling or service latency commitment would need separate evidence.

## Quality gates

The [#143 protocol](offline-quality.md) ran unchanged at k=5 on 18 evaluation queries, with 16 answerable and two unanswerable. Gates were recall ≥0.8, no-answer accuracy 1.0, invalid rate ≤0.05, provider cost ≤$0 and separate citation support ≥0.4. The command exited **1**. All retrieval strategies had zero invalid observations and zero provider spend.

| Strategy | Recall | No-answer accuracy | False abstentions / 16 |
| --- | ---: | ---: | ---: |
| BM25, exact lexical, indexed lexical (each) | 1 | 1 | 0 |
| Exact hybrid | 1 | 0 | 0 |
| Indexed dense | 0.875 | 0 | 0 |
| Indexed dense with four-negative calibration cutoff (0.249136) | 0.625 | 1 | 6 |

Each indexed strategy abstained on **0/4** supplemental in-domain missing facts. Citation support reached its fixture threshold (2/5 = 0.4), with one judge exception and one invalid return recorded separately. [#146](https://github.com/kevinrawal/nexrag/issues/146) tested a controlled host recipe using supplied normalized fields and a fixed candidate. Its pooled results apply to those notices. Ordinary prose and independently generated claims still need evaluation. [Experiment and limitations](evidence-support.md)

## Repeat locally

From the exact candidate checkout in PowerShell, use a fresh temporary directory. Each benchmark invocation starts a separate interpreter. The process demo loads its fixture module from the checkout and the SDK from the installed wheel.

```powershell
$dir = Join-Path $env:TEMP ("nexrag-147-" + [guid]::NewGuid())
uv build --force-pep517 --wheel --out-dir "$dir/dist"
$wheel = (Get-ChildItem "$dir/dist/*.whl").FullName
foreach ($name in 'indexed','base','published') { uv venv --python 3.12 "$dir/$name" }
$python = "$dir/indexed/Scripts/python.exe"
$base = "$dir/base/Scripts/python.exe"
$published = "$dir/published/Scripts/python.exe"
uv pip install --python $python "${wheel}[indexed]" numpy==2.4.6 psutil==7.2.2 pytest==9.2.0 pytest-cov==7.1.0
uv pip install --python $base $wheel
uv --no-config pip install --default-index https://pypi.org/simple --only-binary :all: --python $published nexrag==1.1.0
& $python -I engineering/qualification/installed_indexed_wheels.py $base $python $published $wheel
& $python -I -m pytest -q -o addopts= --import-mode=importlib -ra tests/unit/test_v1_indexed_sdk.py tests/unit/test_v1_indexed_storage.py
& $python -m engineering.qualification.indexed_storage_demo
& $python -I engineering/qualification/indexed_operations.py 10000
& $python -I engineering/qualification/indexed_operations.py 100000
& $python -I engineering/qualification/offline_quality.py
```

## Maintainer handoff

- [ ] Record the maintainer's scope decision on [the release tracker](https://github.com/kevinrawal/nexrag/issues/126) before any release that excludes the failed quality criteria. A retrieval-only candidate requires explicit acceptance of the unavailable interval and the abstention and generated-answer exclusions.
- [ ] If those claims remain in scope, keep the release on hold pending passing evidence at the existing gates.
- [ ] For an approved 1.2.0 candidate, check release wording against the accepted scope and rerun qualification on the actual candidate SHA and wheel before release authorization.

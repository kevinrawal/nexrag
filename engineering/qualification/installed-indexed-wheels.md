# Installed indexed wheel compatibility

The qualification matrix builds the checkout's wheel and logs its Git commit. It installs the wheel with and without `[indexed]` in separate environments and installs the published PyPI 1.1.0 wheel in a third. Both distributions report 1.1.0 at this revision. Each isolated process checks the installed module path, distribution metadata and indexed SDK capability. The candidate processes also verify the local wheel source in their installation metadata.

The [rehearsal](installed_indexed_wheels.py) uses a temporary public SQLite catalog and an offline two-dimensional encoder. PyPI 1.1.0 seeds the catalog and can reopen it for lexical retrieval after the candidate publishes a dense generation. A subsequent update and deletion from the older wheel each advance the catalog epoch. The candidate raises `IndexUnavailable` before any rebuild, then reads the revised passage or the empty selection. With the clients closed, the rehearsal restores the pre-edit SQLite backup using the SQLite backup API. The candidate resets the index pointer, verifies dense search is unavailable, rebuilds and recovers the original passage revision. Each build publishes a distinct generation. The base installation still declares Pydantic, PyYAML and regex as its direct core dependencies, and NumPy is available only in the indexed environment.

On local Windows with CPython 3.12.1, SQLite 3.43.1 and NumPy 2.5.5, all eight rehearsal phases and all seven installed indexed SDK tests passed. The workflow runs the same checks on Linux with Python 3.12 and 3.13, Intel macOS with Python 3.12 and Windows with Python 3.12. The jobs record module paths, versions and catalog generations in their logs. The evidence is limited to wheels, local filesystems, public catalogs and synthetic passages. The tested candidate wheel comes from the qualification checkout.

To repeat the local rehearsal with Bash and `uv`, run from the checkout.

```sh
work="$(mktemp -d)"
uv build --force-pep517 --wheel --out-dir "$work/dist"
for env in base indexed published; do
  uv venv --python 3.12 "$work/$env"
done
if [[ -f "$work/base/Scripts/python.exe" ]]; then
  python_path=Scripts/python.exe
else
  python_path=bin/python
fi
wheels=("$work"/dist/*.whl)
wheel="${wheels[0]}"
uv pip install --python "$work/base/$python_path" "$wheel"
uv pip install --only-binary numpy --python "$work/indexed/$python_path" "$wheel[indexed]"
uv --no-config pip install --default-index https://pypi.org/simple --only-binary :all: \
  --python "$work/published/$python_path" nexrag==1.1.0
"$work/base/$python_path" -I engineering/qualification/installed_indexed_wheels.py \
  "$work/base/$python_path" "$work/indexed/$python_path" "$work/published/$python_path" "$wheel"
```

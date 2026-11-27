# adapter: turn input meshes into what a consumer expects

First use: P2I-LReg CT livers → `nonrigid-data-generation-pipeline` (its `--mesh_source_folder`).

```
            config.yaml  (picks the parts by name)
                 │
 Source  ──►  Step ─► Step ─► Step  ──►  Target
 reads files   each: Mesh in → Mesh out   writes what one consumer expects
 → Mesh        (fix something, or run checks)
                 │
           Runner: loops over meshes, writes one report per mesh
```

## Run

From the repository root, in the `regis` environment:

```bash
python -m adapter adapter/configs/p2ilreg_liver.yaml              # all cases
python -m adapter adapter/configs/p2ilreg_liver.yaml --cases 01   # some cases
python -m pytest tests                                            # tests (tiny made-up meshes, ~2 s)
```

Output goes to the config's `out` folder, which is **deleted and rebuilt on every run** (the runner refuses to empty a
folder it did not make):

| Path | Contents |
|---|---|
| `meshes/` | what the target writes, e.g. `01/liver.vtp` |
| `reports/<case>_<name>.json` | status, every part's log entry (what it did or measured), the final transform |
| `config.yaml` | the config that made this folder |

## Rules every part can rely on

- A `Mesh` (`mesh.py`) is a case id, an object name, vertices **in metres**, triangles, a `transform` and a `log`.
- **Units:** metres inside the adapter. Only sources (reading) and targets (writing) convert.
- **Frame:** `transform` maps the source file's frame to the current one; a step that moves the mesh must update it.
- **Never modify a mesh:** return a new one with `mesh.replace(...)` / `mesh.logged(entry)`.
- **Log what you did** with `mesh.logged({...})`; it becomes the report.
- A step that cannot go on raises `StepFailed(message, mesh)`. The runner reports that case and moves to the next.

## Parts

| Kind | Interface (`interfaces.py`) | Available |
|---|---|---|
| source | `load(cases) -> meshes` | `mesh_files`: files found by a path pattern with a `{case}` placeholder |
| step | `apply(mesh) -> mesh` | `validate`: runs checks; `on_fail: warn` records, `error` stops the case |
| check | `measure(mesh) -> CheckResult` | `closed`, `one_piece`, `extent` (size within limits: catches unit mistakes) |
| target | `write(mesh) -> path` | `nonrigid_pipeline`: `<case>/<name>.vtp` in mm |

## Add a part

Adding a capability never means editing existing code: add **one new file** in the matching folder and register the
class. Folders are scanned automatically. For example, a new check:

```python
# adapter/checks/my_check.py
from adapter.interfaces import CheckResult
from adapter.mesh import Mesh
from adapter.registry import register


@register("check", "my_check")              # the name used in configs
class MyCheck:
    def __init__(self, limit: float):       # config parameters become constructor arguments
        self.limit = limit

    def measure(self, mesh: Mesh) -> CheckResult:
        value = ...
        if value <= self.limit:
            return CheckResult(passed=True, details={"value": value})
        return CheckResult(passed=False, details={"value": value}, problem=f"value {value} above {self.limit}")
```

Use it in a config as `{type: my_check, limit: 3}`, and add a test with a tiny mesh in `tests/adapter/`.
A step, source or target works the same way, with its own one method (see the table above).

# Skrip pembangun notebook ipynb mandiri dari notebooks_src dan common

import sys
import uuid
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "notebooks_src"
OUT_DIR = ROOT / "notebooks"
COMMON_DIR = ROOT / "common"

HELPERS = {
    "00_shared": ["schema", "spark_env", "splits"],
    "01_LR": ["schema", "spark_env", "splits", "metrics", "tuning", "results_io"],
    "02_RF": ["schema", "spark_env", "splits", "metrics", "tuning", "results_io"],
    "03_MLP": ["schema", "spark_env", "splits", "metrics", "tuning", "results_io"],
    "04_comparison": ["schema", "spark_env", "metrics", "results_io"],
}


# Urai file Python berpenanda sel menjadi daftar pasangan tipe dan isi
def parse_source(text):
    cells = []
    kind = None
    buf = []

    # Simpan sel yang sedang dikumpulkan ke daftar sel
    def flush():
        if kind is None:
            return
        if kind == "markdown":
            body = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in buf)
        else:
            body = "\n".join(buf)
        body = body.strip("\n")
        if body.strip():
            cells.append((kind, body))

    for line in text.splitlines():
        if line.startswith("# %% [markdown]"):
            flush()
            kind, buf = "markdown", []
        elif line.startswith("# %%"):
            flush()
            kind, buf = "code", []
        else:
            buf.append(line)
    flush()
    return cells


# Bersihkan komentar judul dan import internal lalu pisahkan import top-level
def strip_for_notebook(src):
    imports = []
    body = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        if line.startswith("from common.") or line.startswith("import common."):
            continue
        if line.startswith("import ") or line.startswith("from "):
            imports.append(line)
            continue
        body.append(line)
    return imports, "\n".join(body).strip("\n")


# Gabungkan modul common menjadi satu sel kode helper bebas komentar
def helper_cell(modules):
    all_imports = []
    seen = set()
    bodies = []
    for name in modules:
        src = (COMMON_DIR / f"{name}.py").read_text(encoding="utf-8")
        imports, body = strip_for_notebook(src)
        for imp in imports:
            if imp not in seen:
                seen.add(imp)
                all_imports.append(imp)
        if body:
            bodies.append(body)
    header = "\n".join(all_imports)
    joined_bodies = "\n\n\n".join(bodies)
    if header and joined_bodies:
        return f"{header}\n\n{joined_bodies}"
    return header or joined_bodies


# Bangun satu file ipynb beserta sel helper dan metadata kernelspec
def build(name):
    text = (SRC_DIR / f"{name}.py").read_text(encoding="utf-8")
    cells = parse_source(text)
    insert_at = 0
    if cells and cells[0][0] == "markdown" and cells[0][1].lstrip().startswith("# "):
        insert_at = 1
    nb_cells = []
    for idx, (kind, body) in enumerate(cells):
        if idx == insert_at and name in HELPERS:
            nb_cells.append(
                new_markdown_cell(
                    "## 0. Helper bersama\n"
                    "Sel ini dibuat otomatis dari folder `common/` oleh `tools/build_notebooks.py`. "
                    "Jangan diedit di sini, edit sumbernya lalu build ulang."
                )
            )
            nb_cells.append(new_code_cell(helper_cell(HELPERS[name])))
        if kind == "markdown":
            nb_cells.append(new_markdown_cell(body))
        else:
            nb_cells.append(new_code_cell(body))
    if insert_at >= len(cells) and name in HELPERS:
        nb_cells.append(
            new_markdown_cell(
                "## 0. Helper bersama\n"
                "Sel ini dibuat otomatis dari folder `common/` oleh `tools/build_notebooks.py`. "
                "Jangan diedit di sini, edit sumbernya lalu build ulang."
            )
        )
        nb_cells.append(new_code_cell(helper_cell(HELPERS[name])))
    nb = new_notebook(cells=nb_cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    for cell in nb.cells:
        cell["id"] = uuid.uuid4().hex[:8]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.ipynb"
    nbformat.write(nb, out)
    return out


# Jalankan proses build untuk target yang diminta atau seluruh notebooks_src
def main(argv):
    names = argv or [p.stem for p in sorted(SRC_DIR.glob("*.py"))]
    if not names:
        print("Belum ada file sumber notebook di notebooks_src/")
        return 0
    for name in names:
        out = build(name)
        print("dibuat:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

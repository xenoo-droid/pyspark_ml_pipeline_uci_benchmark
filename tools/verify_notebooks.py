# Verifikator aturan komentar, docstring, sintaks, dan variabel lintas sel

import ast
import sys
import tokenize
from io import StringIO
from pathlib import Path

import nbformat
from pyflakes import checker, messages

ROOT = Path(__file__).resolve().parent.parent


# Periksa bahwa AST bebas docstring dan string ekspresi lepas
def check_docstrings_and_loose_strings(tree, label):
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ast.get_docstring(node, clean=False) is not None:
                name = getattr(node, "name", "module")
                problems.append(f"{label}: docstring pada {name}")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            problems.append(f"{label}: string ekspresi lepas di baris {node.lineno}")
    return problems


# Pastikan file py hanya memakai komentar untuk judul program dan judul fungsi/kelas
def check_py_comments(src, label):
    problems = []
    lines = src.splitlines()
    for tok in tokenize.generate_tokens(StringIO(src).readline):
        if tok.type != tokenize.COMMENT:
            continue
        lineno, col = tok.start
        if lineno == 1 and col == 0:
            continue
        line_text = lines[lineno - 1]
        if line_text[:col].strip():
            problems.append(f"{label}: komentar inline tidak diizinkan di baris {lineno}")
            continue
        next_line = None
        for j in range(lineno, len(lines)):
            if lines[j].strip():
                next_line = lines[j]
                break
        if next_line is None:
            problems.append(f"{label}: komentar tanpa fungsi/kelas di baris {lineno}")
            continue
        next_indent = len(next_line) - len(next_line.lstrip(" "))
        stripped_next = next_line.lstrip(" ")
        is_def = stripped_next.startswith(("def ", "async def ", "class "))
        if not is_def or next_indent != col:
            problems.append(
                f"{label}: komentar di baris {lineno} harus tepat di atas definisi def/class pada indentasi sama"
            )
    return problems


# Pastikan potongan kode bebas komentar sama sekali
def check_no_comments(src, label):
    problems = []
    for tok in tokenize.generate_tokens(StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            problems.append(f"{label}: komentar di baris {tok.start[0]}: {tok.string[:40]}")
    return problems


# Verifikasi satu file Python framework terhadap sintaks, komentar, docstring, dan pyflakes
def check_py_file(path):
    label = str(path.relative_to(ROOT)).replace("\\", "/")
    src = path.read_text(encoding="utf-8")
    problems = []
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"{label}: sintaks error {exc}"]
    problems.extend(check_docstrings_and_loose_strings(tree, label))
    problems.extend(check_py_comments(src, label))
    res = checker.Checker(tree, filename=label)
    for msg in res.messages:
        if isinstance(msg, messages.UndefinedName):
            problems.append(f"{label}: variabel tak terdefinisi: {msg.message % msg.message_args} (baris {msg.lineno})")
    return problems


# Verifikasi satu notebook ipynb untuk struktur heading, sintaks, komentar, dan variabel
def check_notebook(path):
    problems = []
    nb = nbformat.read(path, as_version=4)
    code_sources = []
    expected = 0
    prev_md = None
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "markdown":
            prev_md = cell.source
            continue
        label = f"{path.name} sel {idx}"
        src = cell.source
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            problems.append(f"{label}: sintaks error {exc}")
            prev_md = None
            continue
        problems.extend(check_docstrings_and_loose_strings(tree, label))
        problems.extend(check_no_comments(src, label))
        first = (prev_md or "").strip().splitlines()[0] if prev_md else ""
        if not first.startswith("## "):
            problems.append(f"{label}: tidak diawali sel Markdown '## N. Judul'")
        else:
            num = first[3:].split(".")[0]
            if not num.isdigit() or int(num) != expected:
                problems.append(f"{label}: nomor heading '{first}' tidak berurutan, harusnya {expected}")
            expected = int(num) + 1 if num.isdigit() else expected + 1
        code_sources.append(src)
        prev_md = None
    if code_sources:
        combined = "\n\n".join(code_sources)
        tree = ast.parse(combined)
        res = checker.Checker(tree, filename=path.name)
        for msg in res.messages:
            if isinstance(msg, messages.UndefinedName):
                problems.append(
                    f"{path.name}: variabel tak terdefinisi: {msg.message % msg.message_args} (baris gabungan {msg.lineno})"
                )
    return problems


# Verifikasi seluruh file framework di folder common dan tools
def check_framework():
    problems = []
    for folder in ("common", "tools"):
        for p in sorted((ROOT / folder).glob("*.py")):
            problems.extend(check_py_file(p))
    return problems


# Jalankan verifikasi framework dan notebook ipynb target
def main(argv):
    targets = [Path(a) for a in argv] or sorted((ROOT / "notebooks").glob("*.ipynb"))
    problems = check_framework()
    for nb_path in targets:
        problems.extend(check_notebook(nb_path))
    if problems:
        print("\n".join(problems))
        print(f"GAGAL: {len(problems)} masalah")
        return 1
    n_py = len(list((ROOT / "common").glob("*.py"))) + len(list((ROOT / "tools").glob("*.py")))
    print(f"OK: {n_py} file py framework dan {len(targets)} notebook lolos verifikasi")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

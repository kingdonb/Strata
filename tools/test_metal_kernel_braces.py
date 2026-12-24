"""Every .metal file closes what it opens (this fork).

The engine compiles its Metal kernels when it starts, not when it is built, so a kernel file that does not compile still
builds and links, and no Linux check sees it. That happened: the v0.2.20 merge (594a266e5, 2026-11-22) lost one closing
brace in engine/metal/kernels/quant.metal, and every library that begins with that file stopped compiling on a Mac.
q36_compile_test (engine/metal/tests) is the real test; it needs a Mac. This one needs nothing and finds that mistake.
"""
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOT_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])\'', re.S)


def brace_problems(text: str) -> list[str]:
    """The lines where braces do not add up. The branches of an #if each start at the depth of the #if."""
    code = NOT_CODE.sub(lambda m: " " + "\n" * m.group(0).count("\n"), text)
    depth, branches, problems = 0, [], []
    for number, line in enumerate(code.split("\n"), 1):
        word = re.match(r"\s*#\s*(if|elif|else|endif)", line)
        if word is None:
            depth += line.count("{") - line.count("}")
            if depth < 0:
                problems.append(f"line {number}: a closing brace too many")
                depth = 0
        elif word[1] == "if":
            branches.append([depth, None])
        elif not branches:
            problems.append(f"line {number}: #{word[1]} without #if")
        elif word[1] == "endif":
            _, first = branches.pop()
            if first is not None and first != depth:
                problems.append(f"line {number}: the branches of this #if end {first} and {depth} braces deep")
        else:
            if branches[-1][1] is None:
                branches[-1][1] = depth
            depth = branches[-1][0]
    if depth:
        problems.append(f"end of file: {depth} brace(s) still open")
    return problems


class MetalKernelBraces(unittest.TestCase):
    def test_every_metal_file_closes_what_it_opens(self):
        names = subprocess.run(["git", "ls-files", "-z", "--", "*.metal"], cwd=ROOT, check=True,
                               capture_output=True, text=True).stdout.split("\0")
        files = [ROOT / name for name in names if name]
        self.assertGreater(len(files), 50, "the kernel files moved: this test would pass on nothing")
        for file in files:
            with self.subTest(file=str(file.relative_to(ROOT))):
                self.assertEqual(brace_problems(file.read_text(encoding="utf-8")), [])

    def test_the_lost_brace_is_found(self):
        good = "float f() {\n    return 1.0f;\n}\n\nfloat g() {\n    return 2.0f;\n}\n"
        self.assertEqual(brace_problems(good), [])
        self.assertEqual(brace_problems(good.replace("}\n\n", "\n", 1)), ["end of file: 1 brace(s) still open"])

    def test_comments_strings_and_branches_do_not_count(self):
        self.assertEqual(brace_problems("// {\n/* { \n { */\nconstant char c = '{';\n"), [])
        self.assertEqual(brace_problems("#if A\nif (x) {\n#else\nif (y) {\n#endif\n}\n"), [])
        self.assertIn("line 5: the branches of this #if end 1 and 0 braces deep",
                      brace_problems("#if A\nif (x) {\n#else\nif (y)\n#endif\n}\n"))


if __name__ == "__main__":
    unittest.main()

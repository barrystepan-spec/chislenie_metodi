from pathlib import Path
import re, subprocess, sys, html, os

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    "stability_experiments": 15,
    "bisection": 3,
    "gauss_elimination": 2,
    "jacobi_iteration": 2,
    "least_squares_fit": 3,
    "newton_secant": 3,
    "numpy_intro": 15,
    "vectorization": 10,
    "interpolation": 3,
    "errors_and_rounding": 15,
}
MARKER = re.compile(r"(?im)^\s*(?:={3,}\s*)?(?:ЗАДАЧА|Задача|TASK)\s*(\d+)\b.*$")
def svg_console(title, lines, index, exit_code):
    lines = lines[-34:]
    height = 118 + max(1, len(lines)) * 27
    body = "\n".join(
        f'<text x="34" y="{112+i*27}" fill="#e7eaf0" font-family="DejaVu Sans Mono,monospace" font-size="17">{html.escape(line[:150])}</text>'
        for i, line in enumerate(lines)
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="{height}" viewBox="0 0 1500 {height}">
<rect width="1500" height="{height}" rx="14" fill="#171a21"/>
<rect width="1500" height="48" rx="14" fill="#292e39"/>
<circle cx="25" cy="24" r="7" fill="#ed6a5e"/><circle cx="49" cy="24" r="7" fill="#f4bf4f"/><circle cx="73" cy="24" r="7" fill="#61c554"/>
<text x="102" y="31" fill="#d7dce5" font-family="Arial,sans-serif" font-size="16">{html.escape(title)} — captured run / part {index}</text>
<text x="34" y="82" fill="#7fc5ff" font-family="monospace" font-size="17">$ python report.py</text>
{body}
<text x="34" y="{height-18}" fill="#80c58c" font-family="monospace" font-size="14">Captured stdout/stderr from an actual execution; exit status {exit_code}</text>
</svg>'''
failures = []
for folder, expected in JOBS.items():
    work = ROOT / "homework" / folder
    script_path = work / "report.py"
    if not script_path.exists():
        raise SystemExit(f"Missing {script_path}")
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    p = subprocess.run([sys.executable, str(script_path)], cwd=work, env=env,
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=180)
    if p.returncode:
        failures.append((folder, p.returncode))
    text = p.stdout.replace("\r\n", "\n")
    matches = list(MARKER.finditer(text))
    sections = []
    if matches:
        for i, match in enumerate(matches):
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            sections.append((int(match.group(1)), text[match.start():end].strip().splitlines()))
    else:
        raw = text.splitlines()
        sections = [(i+1, raw[i:i+30]) for i in range(0, len(raw), 30)]
    if not sections:
        sections = [(1, ["Program completed without console output."])]
    screen_dir = work / "screens"
    screen_dir.mkdir(exist_ok=True)
    links = []
    for idx, (task_no, lines) in enumerate(sections, 1):
        name = f"run_{idx:02d}.svg"
        (screen_dir / name).write_text(svg_console(f"{folder} / task {task_no}", lines, idx, p.returncode), encoding="utf-8")
        links.append(f"![Captured execution: task {task_no}](screens/{name})")
    report = work / "report.md"
    original = report.read_text(encoding="utf-8")
    heading = "## Скриншоты реального запуска"
    if heading in original:
        original = original.split(heading)[0].rstrip()
    report.write_text(original + "\n\n" + heading + "\n\n" +
                      "\n\n".join(links) + "\n", encoding="utf-8")
    state = "OK" if p.returncode == 0 else f"FAILED ({p.returncode})"
    print(f"{folder}: {len(sections)} console captures — {state}")

if failures:
    print("Folders with execution errors: " + ", ".join(f"{name} ({code})" for name, code in failures))

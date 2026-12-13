#!/usr/bin/env python3
"""Execute the notebooks in ipynb/ headless and overwrite them with the new outputs.

Usage (from anywhere):
    venv/bin/python tools/run_notebooks.py                  # all notebooks tracked by git
    venv/bin/python tools/run_notebooks.py ncam_ba qrtimecode  # selected notebooks

Notes:
* Notebooks are executed in alphabetical order with ipynb/ as the working directory.
  The order matters for example_gopro_step{1,2,3,4} (each step reads the output of the previous one).
* Do not set MPLBACKEND=Agg.  The '%matplotlib inline/widget' magic in each notebook is used as is,
  and figures are saved as PNG.
* The widget state is not stored in the notebook metadata (same as saving from JupyterLab by default).
* Progress bars (tqdm) are collapsed to their final state, i.e., the text after the last '\\r' in each line.
* A notebook is not overwritten if it fails.  The script stops at the first failure.
"""

import argparse
import os
import subprocess
import sys
import time

import nbformat
from nbclient import NotebookClient

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
NB_DIR = os.path.join(REPO_ROOT, 'ipynb')


def tracked_notebooks():
    out = subprocess.run(['git', 'ls-files', 'ipynb/*.ipynb'], cwd=REPO_ROOT, check=True,
                         capture_output=True, text=True).stdout.split()
    # top-level notebooks only (not ipynb/*/...)
    return sorted(os.path.basename(f) for f in out if os.path.dirname(f) == 'ipynb')


def collapse_cr(text):
    """Keep the last segment of each '\\r'-separated line, as a terminal shows it."""
    lines = []
    for line in text.split('\n'):
        if '\r' in line:
            segs = [s for s in line.split('\r') if s != '']
            line = segs[-1] if segs else ''
        lines.append(line)
    return '\n'.join(lines)


def clean_outputs(nb):
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        # merge consecutive stream outputs of the same name (e.g., each tqdm update is a separate
        # output in nbclient, while JupyterLab merges them), then collapse '\r'
        merged = []
        for o in cell.get('outputs', []):
            if (o.get('output_type') == 'stream' and merged and merged[-1].get('output_type') == 'stream'
                    and merged[-1].get('name') == o.get('name')):
                merged[-1]['text'] += o['text']
            else:
                merged.append(o)
        for o in merged:
            if o.get('output_type') == 'stream':
                o['text'] = collapse_cr(o['text'])
        cell['outputs'] = merged
    nb.metadata.pop('widgets', None)


def run(name, timeout):
    path = os.path.join(NB_DIR, name)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name='python3',
                            resources={'metadata': {'path': NB_DIR}},
                            store_widget_state=False)
    client.execute()
    clean_outputs(nb)
    nbformat.write(nb, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('notebooks', nargs='*', help='notebook names in ipynb/ (".ipynb" can be omitted). Default: all tracked ones')
    parser.add_argument('--timeout', type=int, default=1800, help='timeout per cell in seconds')
    parser.add_argument('--keep-going', action='store_true', help='continue after a failure')
    parser.add_argument('--clean-only', action='store_true', help='only clean up the saved outputs (no execution)')
    args = parser.parse_args()

    names = [n if n.endswith('.ipynb') else n + '.ipynb' for n in args.notebooks] or tracked_notebooks()

    if args.clean_only:
        for n in names:
            path = os.path.join(NB_DIR, n)
            nb = nbformat.read(path, as_version=4)
            clean_outputs(nb)
            nbformat.write(nb, path)
        return
    for n in names:
        if not os.path.isfile(os.path.join(NB_DIR, n)):
            sys.exit(f'not found: ipynb/{n}')

    # Some notebooks (e.g., example_gopro_*) import pycalib without modifying sys.path.
    # The kernel inherits this environment, so use the pycalib in this repository.
    os.environ['PYTHONPATH'] = os.pathsep.join(filter(None, [REPO_ROOT, os.environ.get('PYTHONPATH')]))

    failed = []
    for i, n in enumerate(names):
        t0 = time.time()
        print(f'[{i+1}/{len(names)}] {n} ... ', end='', flush=True)
        try:
            run(n, args.timeout)
            print(f'ok ({time.time() - t0:.1f} s)', flush=True)
        except Exception as e:
            print(f'FAILED ({time.time() - t0:.1f} s)', flush=True)
            print(f'    {type(e).__name__}: {str(e).strip().splitlines()[-1] if str(e).strip() else ""}', flush=True)
            failed.append(n)
            if not args.keep_going:
                break

    if failed:
        print('failed:', ' '.join(failed))
        sys.exit(1)


if __name__ == '__main__':
    main()

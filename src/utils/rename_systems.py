"""Rename the final-evaluation systems in an existing results folder (one-time, safe to rerun).

Old name                      New name
B2_CP  (planner -> CP)        B3      (the B3 of the report; folder final_B3 / final_B3_clean)
B3     (B1 pools -> CP)       B1_CP   (earlier B3, only shown to the human raters)
plus the _clean, _f4 and _f4_clean variants.

Folders are renamed only while a final_B2_CP* folder exists, i.e. before the migration.
JSON / CSV / Markdown outputs are rewritten only while they still contain "B2_CP".
The metrics.json of every final_<name> folder gets system = <name>.

Usage:
  python -m src.utils.rename_systems --results_dir <Drive>/results
"""
import argparse
import json
import re
from pathlib import Path

SUFFIXES = ['', '_clean', '_f4', '_f4_clean']
OLD_B3 = {f'B3{s}': f'B1_CP{s}' for s in SUFFIXES}
OLD_B2_CP = {f'B2_CP{s}': f'B3{s}' for s in SUFFIXES}
MAPPING = {**OLD_B3, **OLD_B2_CP}          # applied simultaneously, never one after the other
TOKEN = re.compile(r'(?<![\w])(' + '|'.join(sorted(map(re.escape, MAPPING), key=len, reverse=True)) + r')(?![\w])')

OUTPUT_FILES = ['human_eval/human_eval_key.json', 'human_eval/four_pipelines/key.json',
                'flagged/flagged_queries.json', 'flagged/metrics_clean_subset.json',
                'human_eval/analysis_4/summary.json', 'human_eval/analysis_4/report.md',
                'human_eval/analysis_4/mean_rank.csv', 'human_eval/analysis_4/winrate.csv',
                'human_eval/analysis_4/by_category.csv', 'human_eval/analysis_4/long.csv',
                'human_eval/human_eval_preview.csv']


def read(path: Path) -> str:
    with open(path, encoding='utf-8', newline='') as f:      # keep \r\n of csv files
        return f.read()


def write(path: Path, text: str):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)


def dump_like(original: str, data) -> str:
    """JSON text in the style of the original file (indent, escaping, trailing newline)."""
    m = re.search(r'\n( +)\S', original)
    text = json.dumps(data, indent=len(m.group(1)) if m else None, ensure_ascii=original.isascii())
    return text + '\n' if original.endswith('\n') else text


def rename_folders(res: Path):
    if not any((res / f'final_{old}').exists() for old in OLD_B2_CP):
        print('folders: already migrated')
        return
    for mapping in (OLD_B3, OLD_B2_CP):    # free final_B3* first, then move final_B2_CP* into it
        for old, new in mapping.items():
            src, dst = res / f'final_{old}', res / f'final_{new}'
            if not src.exists():
                continue
            if dst.exists():
                raise FileExistsError(f'{dst} exists; not overwriting it with {src}')
            src.rename(dst)
            print(f'folder  final_{old} -> final_{new}')


def rename_json(x):
    if isinstance(x, dict):
        return {MAPPING.get(k, k): rename_json(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rename_json(v) for v in x]
    if isinstance(x, str):
        return MAPPING.get(x, x)
    return x


def rename_outputs(res: Path):
    for rel in OUTPUT_FILES:
        path = res / rel
        if not path.exists():
            continue
        text = read(path)
        if 'B2_CP' not in text:
            continue
        if path.suffix == '.json':
            text = dump_like(text, rename_json(json.loads(text)))
        else:
            text = TOKEN.sub(lambda m: MAPPING[m.group(1)], text)
        write(path, text)
        print('updated', rel)


def fix_metrics(res: Path):
    for path in sorted(res.glob('final_*/metrics.json')):
        name = path.parent.name[len('final_'):]
        text = read(path)
        m = json.loads(text)
        if m.get('system') == name and m.get('config', {}).get('name', name) == name:
            continue
        m['system'] = name
        if 'name' in m.get('config', {}):
            m['config']['name'] = name
        write(path, dump_like(text, m))
        print('updated', path.relative_to(res))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', required=True)
    res = Path(p.parse_args().results_dir)
    rename_folders(res)
    rename_outputs(res)
    fix_metrics(res)


if __name__ == '__main__':
    main()

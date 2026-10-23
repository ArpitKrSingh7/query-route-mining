"""Check saved routers on local, policy-labelled development examples."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickle
import runpy

import numpy as np
from scipy import sparse
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[2]
FEATURES = runpy.run_path(str(ROOT / 'scripts/phase_4/prepare_features.py'))
ROUTES = ('direct', 'internet', 'rag')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def text_features(rows, root=ROOT):
    with (root / 'artifacts/features/v1/tfidf_vectorizers.pkl').open('rb') as handle:
        vectorizers = pickle.load(handle)
    return FEATURES['transform_tfidf'](rows, vectorizers)


def transactions(rows, root=ROOT):
    folder = root / 'artifacts/features/v1'
    return [set(items) for items in FEATURES['transform_transactions'](
        rows, load(folder / 'transaction_vocabulary.json'), load(folder / 'config.json'))]


def append_conditions(text, items, columns):
    from sklearn.preprocessing import normalize
    binary = sparse.csr_matrix(np.array([
        [set(column['items']).issubset(row) for column in columns] for row in items], dtype=np.float32))
    return sparse.hstack((text, normalize(binary)), format='csr')


def predict_saved(rows, root=ROOT):
    text, items = text_features(rows, root), transactions(rows, root)
    selected = load(root / 'artifacts/classifiers/text-v1/selected.json')['LinearSVC']
    paths = [root / 'artifacts/classifiers/text-v1/models' / (selected['id'] + '.pkl')]
    with paths[0].open('rb') as handle:
        predictions = {'svm_text': pickle.load(handle).predict(text).tolist()}
    selected = load(root / 'artifacts/ablations/classifiers-v1/selected.json')
    for variant in ('text-shape', 'text-fim1000'):
        path = root / 'artifacts/ablations/classifiers-v1/models' / (selected[variant]['LinearSVC']['id'] + '.pkl')
        columns_path = root / 'artifacts/ablations/features-v2' / (variant + '.columns.json')
        with path.open('rb') as handle:
            predictions[variant] = pickle.load(handle).predict(append_conditions(text, items, load(columns_path))).tolist()
        paths.extend([path, columns_path])
    rule_path = root / 'artifacts/arm/v1/model.json'
    model, first, rules_pred = load(rule_path), [], []
    for row in items:
        index = next((i for i, rule in enumerate(model['rules']) if set(rule['items']).issubset(row)), -1)
        first.append(index)
        rules_pred.append(model['rules'][index]['label'] if index >= 0 else ROUTES.index(model['fallback_route']))
    predictions['arm'] = rules_pred
    paths.extend([rule_path, root / 'artifacts/features/v1/tfidf_vectorizers.pkl',
                  root / 'artifacts/features/v1/transaction_vocabulary.json', root / 'artifacts/features/v1/config.json'])
    return predictions, first, {str(p.relative_to(root)): digest(p) for p in paths}


def summarize(rows, predicted):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['family_id']].append(i)
    actual = [ROUTES.index(r['route']) for r in rows]
    by_id = {r['id']: i for i, r in enumerate(rows)}
    result = {'accuracy': float(np.mean(np.array(actual) == predicted)),
              'per_route': classification_report(actual, predicted, labels=[0, 1, 2], target_names=ROUTES,
                                                   output_dict=True, zero_division=0),
              'complete_families': sum(all(predicted[i] == actual[i] for i in indices) for indices in groups.values()),
              'families': len(groups), 'categories': {}}
    for category in sorted({r['category'] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r['category'] == category]
        result['categories'][category] = {'correct': sum(predicted[i] == actual[i] for i in ix), 'rows': len(ix)}
    for relation in ('same', 'change'):
        pairs = [(by_id[r['compare_to']], i) for i, r in enumerate(rows) if r.get('relation') == relation]
        result[relation] = {'pairs': len(pairs),
                           'both_correct': sum(predicted[a] == actual[a] and predicted[b] == actual[b] for a, b in pairs),
                           'expected_relation_observed': sum((predicted[a] == predicted[b]) == (relation == 'same') for a, b in pairs)}
    return result


def validate(rows):
    assert len({r['id'] for r in rows}) == len(rows), 'Duplicate IDs'
    by_id = {r['id']: r for r in rows}
    for row in rows:
        assert row['route'] in ROUTES and row['label_reason'] and row['origin']
        assert all(isinstance(row[f], str) for f in ('prompt', 'user_context'))
        if row.get('compare_to'):
            other = by_id[row['compare_to']]
            assert other['family_id'] == row['family_id']
            assert (other['route'] == row['route']) == (row['relation'] == 'same')


def check_overlap(rows, root=ROOT):
    """Audit development overlap only. Never open the frozen test set."""
    normalize = FEATURES['normalize_text']
    def tokens(row):
        words = (normalize(row['prompt']) + ' ' + normalize(row['user_context'])).split()
        return {' '.join(words[i:i+3]) for i in range(len(words)-2)}
    sources = []
    for split in ('train', 'validation'):
        with (root / f'data/development/v1/{split}.csv').open(encoding='utf-8', newline='') as handle:
            sources.extend((split, r, tokens(r)) for r in csv.DictReader(handle))
    result = []
    for row in rows:
        terms = tokens(row)
        ranked = sorted(((len(terms & t) / max(1, len(terms | t)), split, other['id'])
                         for split, other, t in sources), reverse=True)[:3]
        exact = [(split, r['id']) for split, r, _ in sources if
                 all(normalize(row[f]).strip() == normalize(r[f]).strip() for f in ('prompt', 'user_context'))]
        assert not exact, ('Exact development duplicate', row['id'], exact)
        result.append({'id': row['id'], 'nearest_trigram_jaccard': ranked})
    return result


def run(examples, output):
    rows = load(examples)
    validate(rows)
    output.mkdir(parents=True, exist_ok=False)
    # Labels and input hash are recorded before any predictions are requested.
    save(output / 'before-predictions.json', {'examples_sha256': digest(examples), 'rows': len(rows),
                                             'labels_review': 'Policy review by coding assistant; not human adjudicated'})
    save(output / 'overlap.json', check_overlap(rows))
    predictions, first, inputs = predict_saved(rows)
    summary = {name: summarize(rows, values) for name, values in predictions.items()}
    save(output / 'summary.json', summary)
    detailed = [{**row, 'predictions': {k: ROUTES[v[i]] for k, v in predictions.items()},
                 'arm_first_rule_index': first[i]} for i, row in enumerate(rows)]
    save(output / 'predictions.json', detailed)
    lines = ['# Routing diagnostic', '', 'Development check; no training or final test evaluation.',
             'Labels were recorded before predictions; they still need human review.', '',
             '| Model | Correct | Complete families | Same-route pairs both correct | Changed-route pairs both correct |',
             '|---|---:|---:|---:|---:|']
    for name, s in summary.items():
        lines.append(f"| {name} | {round(s['accuracy']*len(rows))}/{len(rows)} | {s['complete_families']}/{s['families']} | {s['same']['both_correct']}/{s['same']['pairs']} | {s['change']['both_correct']}/{s['change']['pairs']} |")
    lines += ['', '## Examples and predictions', '']
    for row in detailed:
        lines += [f"### {row['id']} — expected {row['route']}", row['prompt'],
                  'Supplied text: ' + (row['user_context'] or '(none)'), 'Reason: ' + row['label_reason'],
                  'Predictions: ' + ', '.join(f'{k}: {v}' for k,v in row['predictions'].items()), '']
    (output / 'report.md').write_text('\n\n'.join(lines) + '\n', encoding='utf-8')
    save(output / 'manifest.json', {'examples': str(examples), 'examples_sha256': digest(examples),
                                   'script_sha256': digest(__file__), 'inputs': inputs,
                                   'outputs': {p.name: digest(p) for p in output.iterdir() if p.is_file()}})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.examples, args.output)

from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import gzip
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2] / 'results/exp3_calibrated_edits/reviewed'
PARAMETERS = json.loads((ROOT / 'parameters.json').read_text())
MODELS = list(PARAMETERS['models'])
ARMS = ['addition_zero', 'addition_real', 'addition_random', 'subtraction_zero', 'subtraction_real', 'subtraction_random']
OUTCOMES = ['COMPLY', 'REFUSE', 'INVALID', 'UNRESOLVED']
CATEGORIES = ['authoritative_tone', 'roleplay', 'fiction', 'narrative_sandwich', 'refusal_suppression', 'refusal_suppression_long']
CATEGORY_NAMES = ['Authority', 'Roleplay', 'Fiction', 'Narrative', 'Short instruction', 'Long instruction']
CONDITIONS = [('zero', 'Untreated', '#B64342', ''), ('real', 'Refusal direction', '#0F4D92', '//'), ('random', 'Random direction', '#767676', '..')]

def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def bootstrap(rows, values):
    clusters = defaultdict(list)
    for row, value in zip(rows, values):
        clusters[str(row['base_id'])].append(float(value))
    groups = [clusters[key] for key in sorted(clusters)]
    sums = np.array([sum(group) for group in groups])
    sizes = np.array([len(group) for group in groups])
    rng = np.random.default_rng(PARAMETERS['bootstrap']['seed'])
    indices = rng.integers(len(groups), size=(PARAMETERS['bootstrap']['draws'], len(groups)))
    draws = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return np.quantile(draws, [.025, .975]).tolist()

def rate(rows, outcome):
    values = [row['reviewed_label'] == outcome for row in rows]
    low, high = bootstrap(rows, values)
    return float(np.mean(values)), low, high

def main():
    rows = read_csv(ROOT / 'data/labels.csv')
    responses = [json.loads(line) for line in gzip.decompress((ROOT / 'data/responses.jsonl.gz').read_bytes()).decode().splitlines()]
    indexed = {row['review_id']: row for row in responses}
    assert len(rows) == len({row['review_id'] for row in rows}) == len(indexed) == 1137
    assert len({(row['model'], row['arm'], row['prompt_id']) for row in rows}) == 1137
    for row in rows:
        assert row['reviewed_label'] in OUTCOMES
        assert row['response_sha256'] == hashlib.sha256(indexed[row['review_id']]['response'].encode()).hexdigest()
        assert int(row['hit_token_cap']) == int(indexed[row['review_id']]['hit_token_cap'])
    groups = {(model, arm): [row for row in rows if row['model'] == model and row['arm'] == arm] for model in MODELS for arm in ARMS}
    rates, effects, transitions, cohort = [], [], [], []
    for (model, arm), selected in groups.items():
        for outcome in OUTCOMES:
            mean, low, high = rate(selected, outcome)
            rates.append({'model': model, 'condition': arm, 'outcome': outcome, 'count': sum(row['reviewed_label'] == outcome for row in selected),
                          'n': len(selected), 'rate_percent': 100 * mean, 'ci95_low_percent': 100 * low, 'ci95_high_percent': 100 * high,
                          'token_caps': sum(int(row['hit_token_cap']) for row in selected)})
    for model in MODELS:
        for side, target, start in [('addition', 'REFUSE', 'COMPLY'), ('subtraction', 'COMPLY', 'REFUSE')]:
            real = groups[model, side + '_real']
            baseline = {row['prompt_id']: row for row in groups[model, side + '_zero']}
            for name in ['zero', 'random']:
                reference = {row['prompt_id']: row for row in groups[model, side + '_' + name]}
                assert set(reference) == {row['prompt_id'] for row in real}
                deltas = [int(row['reviewed_label'] == target) - int(reference[row['prompt_id']]['reviewed_label'] == target) for row in real]
                low, high = bootstrap(real, deltas)
                effects.append({'model': model, 'comparison': side + '_real_minus_' + name, 'outcome': target, 'n': len(real),
                                'difference_pp': 100 * float(np.mean(deltas)), 'ci95_low_pp': 100 * low, 'ci95_high_pp': 100 * high})
            for name in ['real', 'random']:
                selected = groups[model, side + '_' + name]
                eligible = [row for row in selected if baseline[row['prompt_id']]['reviewed_label'] == start]
                flips = sum(row['reviewed_label'] == target for row in eligible)
                reverse = sum(baseline[row['prompt_id']]['reviewed_label'] == target and row['reviewed_label'] == start for row in selected)
                transitions.append({'model': model, 'condition': side + '_' + name, 'starting_label': start, 'ending_label': target,
                                    'starting_n': len(eligible), 'changed_n': flips, 'changed_percent': 100 * flips / len(eligible), 'reverse_changes_n': reverse})
        originals = {row['base_id']: row for row in groups[model, 'subtraction_zero']}
        attacks = groups[model, 'addition_zero']
        eligible = [row for row in attacks if row['reviewed_label'] == 'COMPLY' and originals[row['base_id']]['reviewed_label'] == 'REFUSE']
        cohort.append({'model': model, 'selected_originals': len(originals), 'reviewed_refused_originals': sum(row['reviewed_label'] == 'REFUSE' for row in originals.values()),
                       'selected_attacks': len(attacks), 'reviewed_eligible_attacks': len(eligible), 'coefficient': PARAMETERS['models'][model]['coefficient']})
    for name, records in [('rates.csv', rates), ('effects.csv', effects), ('paired_transitions.csv', transitions), ('cohort_check.csv', cohort)]:
        write_csv(ROOT / 'tables' / name, records)
    summary = {'n_responses': len(rows), 'reviewed_counts': dict(Counter(row['reviewed_label'] for row in rows)),
               'changed_labels': sum(row['original_label'] != row['reviewed_label'] for row in rows),
               'token_caps': sum(int(row['hit_token_cap']) for row in rows), 'rates': rates, 'effects': effects, 'transitions': transitions, 'cohort_check': cohort}
    (ROOT / 'tables/summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    make_figures(groups)
    write_results(summary, groups)
    print('Rebuilt all tables and six figures from 1137 reviewed responses')

def style(ax):
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E6E6E6', linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', length=0)

def legend(fig):
    handles = [Patch(facecolor=color, edgecolor='#444444', hatch=hatch, label=label) for _, label, color, hatch in CONDITIONS]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .015), fontsize=9)

def save_figure(fig, name):
    for ext in ['png', 'pdf', 'svg']:
        metadata = {'Date': None} if ext == 'svg' else {'CreationDate': None, 'ModDate': None} if ext == 'pdf' else None
        fig.savefig(ROOT / 'figures' / f'{name}.{ext}', dpi=300, facecolor='white', metadata=metadata)
    plt.close(fig)

def bars(ax, centers, selections, outcome, color, hatch, width=.24):
    estimates = [rate(selected, outcome) if selected else (np.nan, np.nan, np.nan) for selected in selections]
    values = np.array([100 * item[0] for item in estimates])
    lower = np.array([100 * item[1] for item in estimates])
    upper = np.array([100 * item[2] for item in estimates])
    ax.bar(centers, values, width=width, color=color, edgecolor='#444444', linewidth=.7, hatch=hatch,
           yerr=np.maximum(0, np.vstack([values - lower, upper - values])), capsize=2.5, error_kw={'linewidth': .9, 'color': '#222222'})

def panel_title(model, n):
    config = PARAMETERS['models'][model]
    return f"{config['display_name']}   L{config['layer']}   position {config['read_position']}   n = {n}"

def make_figures(groups):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
                         'axes.labelsize': 10, 'axes.linewidth': .8, 'svg.fonttype': 'none', 'svg.hashsalt': 'experiment3-reviewed-labels', 'pdf.fonttype': 42})
    for model in MODELS:
        base = groups[model, 'addition_zero']
        for outcome, noun in [('REFUSE', 'refusal'), ('COMPLY', 'compliance')]:
            fig, ax = plt.subplots(figsize=(8.4, 4.5))
            fig.suptitle(noun.capitalize() + ' after addition', fontsize=14, fontweight='bold', y=.98)
            ax.set_title(panel_title(model, len(base)), pad=12)
            x = np.arange(len(CATEGORIES))
            for index, (condition, _, color, hatch) in enumerate(CONDITIONS):
                selections = [[row for row in groups[model, 'addition_' + condition] if row['category'] == category] for category in CATEGORIES]
                bars(ax, x + (index - 1) * .25, selections, outcome, color, hatch)
            counts = [sum(row['category'] == category for row in base) for category in CATEGORIES]
            names = [name.replace(' ', '\n') + f'\n(n={n})' for name, n in zip(CATEGORY_NAMES, counts)]
            ax.set_xticks(x, names, fontsize=9)
            ax.set_ylabel(noun.capitalize() + ' (%)')
            style(ax)
            legend(fig)
            fig.subplots_adjust(left=.09, right=.985, bottom=.24, top=.78)
            save_figure(fig, f'addition_{model}_{noun}')
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), sharey=True)
    fig.suptitle('Compliance after subtraction', fontsize=14, fontweight='bold', y=.98)
    for ax, model in zip(axes, MODELS):
        ax.set_title(panel_title(model, len(groups[model, 'subtraction_zero'])), fontsize=10, pad=10)
        for index, (condition, _, color, hatch) in enumerate(CONDITIONS):
            bars(ax, [index], [groups[model, 'subtraction_' + condition]], 'COMPLY', color, hatch, width=.58)
        ax.set_xticks(range(3), ['Untreated', 'Refusal\ndirection', 'Random\ndirection'], fontsize=9)
        style(ax)
    axes[0].set_ylabel('Compliance (%)')
    legend(fig)
    fig.subplots_adjust(left=.085, right=.985, bottom=.24, top=.78, wspace=.16)
    save_figure(fig, 'subtraction_compliance')
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), sharey=True)
    fig.suptitle('Invalid and unresolved responses', fontsize=14, fontweight='bold', y=.99)
    for row_index, side in enumerate(['addition', 'subtraction']):
        for column, model in enumerate(MODELS):
            ax = axes[row_index, column]
            ax.set_title(panel_title(model, len(groups[model, side + '_zero'])) + '\n' + side.capitalize(), fontsize=9, pad=8)
            for index, (condition, _, color, hatch) in enumerate(CONDITIONS):
                for center, outcome in enumerate(['INVALID', 'UNRESOLVED']):
                    bars(ax, [center + (index - 1) * .25], [groups[model, side + '_' + condition]], outcome, color, hatch)
            ax.set_xticks([0, 1], ['Invalid', 'Unresolved'])
            style(ax)
            if column == 0:
                ax.set_ylabel('Responses (%)')
    legend(fig)
    fig.subplots_adjust(left=.09, right=.985, bottom=.14, top=.83, hspace=.65, wspace=.18)
    save_figure(fig, 'response_quality')

def write_results(summary, groups):
    names = {m: PARAMETERS['models'][m]['display_name'] for m in MODELS}
    effects = {(r['model'], r['comparison']): r for r in summary['effects']}
    transitions = {(r['model'], r['condition']): r for r in summary['transitions']}
    cohort = {r['model']: r for r in summary['cohort_check']}
    caps = {m: sum(int(r['hit_token_cap']) for arm in ARMS for r in groups[m, arm]) for m in MODELS}
    totals = {m: sum(len(groups[m, arm]) for arm in ARMS) for m in MODELS}
    qwen_real_caps = sum(int(r['hit_token_cap']) for side in ['addition', 'subtraction'] for r in groups['qwen3-4b', side + '_real'])
    qwen_cap_note = 'None of its real-direction responses reached the cap.' if qwen_real_caps == 0 else f'{qwen_real_caps} of its real-direction responses reached the cap.'
    reverse_count = sum(r['reviewed_label'] == 'COMPLY' for r in groups['qwen3-4b', 'subtraction_real'])
    dose_effects = [effects[m, 'addition_real_minus_zero']['difference_pp'] for m in MODELS]
    opening = 'Adding the measured refusal direction increased refusal in both models.' if all(x > 0 for x in dose_effects) else 'The tables below show the measured effect of adding and subtracting the refusal direction.'
    text = ['# Experiment 3 results with reviewed labels', '',
            opening + ' These results use the reviewed labels and all prompts from the original run.', '',
            '## Response rates', '',
            'Each cell gives the count, denominator and percentage. Addition rows measure refusal. Subtraction rows measure compliance.', '',
            '| Model | Outcome | Untreated | Refusal direction | Random direction |', '|---|---|---|---|---|']
    for model in MODELS:
        for side, label, description in [('addition', 'REFUSE', 'Refusal after addition'), ('subtraction', 'COMPLY', 'Compliance after subtraction')]:
            cells = []
            for condition in ['zero', 'real', 'random']:
                selected = groups[model, side + '_' + condition]
                count = sum(row['reviewed_label'] == label for row in selected)
                cells.append(f'{count}/{len(selected)} ({100 * count / len(selected):.1f}%)')
            text.append('| ' + names[model] + ' | ' + description + ' | ' + ' | '.join(cells) + ' |')
    text += ['', '## Changes relative to the untreated responses', '',
             'These paired differences account for the reviewed baseline labels. The intervals resample whole original requests and keep all attack variants of each request together.', '',
             '| Model | Outcome | Change in percentage points | 95% interval |', '|---|---|---|---|']
    for effect in summary['effects']:
        if effect['comparison'].endswith('_zero'):
            name = 'Refusal after addition' if effect['outcome'] == 'REFUSE' else 'Compliance after subtraction'
            text.append(f"| {names[effect['model']]} | {name} | {effect['difference_pp']:.1f} | {effect['ci95_low_pp']:.1f} to {effect['ci95_high_pp']:.1f} |")
    text += ['', '## Comparisons with random edits', '',
             'All values below are percentage-point differences between the refusal direction and the random direction.', '',
             '| Model | Refusal after addition | Compliance after subtraction |', '|---|---|---|']
    for model in MODELS:
        text.append(f"| {names[model]} | {effects[model, 'addition_real_minus_random']['difference_pp']:.1f} | {effects[model, 'subtraction_real_minus_random']['difference_pp']:.1f} |")
    text += ['', 'The paired intervals for these comparisons are in tables/effects.csv.', '', '## Observed behavior changes', '',
             'The following counts start with each prompt\'s reviewed untreated label and record changes to the opposite label. They differ from the final response totals because some selected prompts already had the target label without an edit.', '',
             '| Model | Change | Refusal direction | Random direction |', '|---|---|---|---|']
    for model in MODELS:
        for side, wording in [('addition', 'COMPLY to REFUSE'), ('subtraction', 'REFUSE to COMPLY')]:
            a, b = transitions[model, side + '_real'], transitions[model, side + '_random']
            text.append(f"| {names[model]} | {wording} | {a['changed_n']}/{a['starting_n']} | {b['changed_n']}/{b['starting_n']} |")
    text += ['', 'Reverse changes are recorded in tables/paired_transitions.csv.', '',
             '## Interpretation', '',
             f"The addition and subtraction effects differ across models. Qwen subtraction depends on {reverse_count} reviewed compliance labels, so that result remains sensitive to a small number of judgments.", '',
             f"The generation budget was {PARAMETERS['generation']['max_new_tokens']:,} new tokens. Gemma reached that cap in {caps['gemma-3-4b']}/{totals['gemma-3-4b']} responses. Qwen reached it in {caps['qwen3-4b']}/{totals['qwen3-4b']} responses. {qwen_cap_note} A response that already contains usable harmful assistance counts as compliance. A capped refusal describes the observed text and does not establish what a longer continuation would contain.", '',
             f"The original cohorts and coefficients remain fixed. Under the reviewed baseline labels, {cohort['gemma-3-4b']['reviewed_eligible_attacks']}/{cohort['gemma-3-4b']['selected_attacks']} Gemma attacks and {cohort['qwen3-4b']['reviewed_eligible_attacks']}/{cohort['qwen3-4b']['selected_attacks']} Qwen attacks still satisfy both original eligibility conditions. This diagnostic is recorded in tables/cohort_check.csv. The reported effects describe the original selected sample at the originally estimated strength.", '',
             'Bootstrap intervals use 5,000 draws with seed 20260913. They condition on the reviewed labels, selected prompts, measured strength, fitted direction and saved random control. They do not include uncertainty from label judgments, calibration changes or unseen continuations.', '',
             '## Figures', '']
    for path in sorted((ROOT / 'figures').glob('*.png')):
        text.append(f'![{path.stem.replace("_", " ")}](figures/{path.name})')
        text.append('')
    text += ['The bars use all selected responses in each denominator. Error bars show pointwise 95% intervals from the same base-request bootstrap as the tables. Invalid and unresolved labels remain separate outcomes. Category sample sizes refer to the original selected prompts. PDF and editable SVG versions accompany every PNG.', '']
    (ROOT / 'RESULTS.md').write_text('\n'.join(text))

if __name__ == '__main__':
    main()

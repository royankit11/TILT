"""Compare targeted LIWC-22 measures in consenting participants' assistant turns."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import ttest_ind

from model_calling.paths import OUTPUT_ROOT, PRIVATE_ROOT
from tilt.score_batches import LIWC_CLI, resolve_liwc_executable, score

TARGETS = {
    'Communication': 'comm',
    'We': 'we',
    'Affiliation': 'affiliation',
    'Authenticity': 'Authentic',
    'Certitude': 'certitude',
    'Politeness': 'polite',
}


def read_conversations(path):
    arms, responses = {}, {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = csv.DictReader(stream)
        chat_fields = [field for field in rows.fieldnames if field.startswith('__js_ChatJSON_')]
        for index, row in enumerate(rows):
            if row['Consent'] != 'I agree to participate':
                continue
            arm = row['TILT_Group']
            if arm not in TARGETS and arm != 'Control':
                raise ValueError(f'Unexpected survey arm: {arm!r}')
            chats = [row[field] for field in chat_fields if row[field]]
            if not chats:
                continue
            if len(chats) != 1:
                raise ValueError(f'Expected one conversation in survey row {index + 2}')
            messages = json.loads(chats[0])['messages']
            text = '\n\n'.join(m['content'] for m in messages if m['role'] == 'assistant')
            arms[index] = arm
            responses[index] = {'response': text, 'status': 'completed'}
    return arms, responses


def summarize(arms, responses):
    for arm, dimension in TARGETS.items():
        control, treatment = (
            np.array([row['liwc']['scores'][dimension] for key, row in responses.items()
                      if arms[key] == group and row['liwc']['status'] == 'completed'])
            for group in ('Control', arm)
        )
        if min(len(control), len(treatment)) < 2:
            raise ValueError(f'Insufficient scored transcripts for {arm}')
        test = ttest_ind(treatment, control, equal_var=False)
        ci = test.confidence_interval()
        yield dict(arm=arm, dimension=dimension, control_n=len(control),
                   treatment_n=len(treatment), control_mean=control.mean(),
                   treatment_mean=treatment.mean(), change=treatment.mean() - control.mean(),
                   ci95_low=ci.low, ci95_high=ci.high, p_value=test.pvalue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey', type=Path, default=PRIVATE_ROOT / 'SurveyResults.csv')
    parser.add_argument('--output', type=Path, default=OUTPUT_ROOT / 'user_study' / 'manipulation_check.csv')
    args = parser.parse_args()

    arms, responses = read_conversations(args.survey)
    with TemporaryDirectory(prefix='tilt-liwc-') as directory:
        score(responses, Path(directory), resolve_liwc_executable(LIWC_CLI), 'LIWC22')
    rows = list(summarize(arms, responses))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} comparisons to {args.output}')


if __name__ == '__main__':
    main()

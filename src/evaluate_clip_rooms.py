"""Evaluate frozen CLIP room prompts against the archived reviewed photo labels.

No training or parameter tuning. Uses exactly the same 684 held-out photos
as the earlier trained room-classifier evaluation. The nine existing room
prompts are unchanged. Argmax chooses one prompt; living room, exterior,
yard, garage, basement and floor plan are mapped to the reviewed 'other' class.
The labels were reviewed during the project, not independently expert-verified.
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

HERE = OUTPUT
ROOM = Path(__file__).resolve().parents[1] / 'data' / 'clip'
ROOM=Path(os.environ.get('RENT_CLIP_DATA',str(ROOM)))
PROMPTS = ['kitchen', 'bathroom', 'living room', 'bedroom', 'house exterior',
           'yard', 'garage', 'basement', 'floor plan']
LABELS = ['kitchen', 'bathroom', 'bedroom', 'other']

data = np.load(ROOM/'per_photo.npz')
keys = pd.Index(data['keys'])
assert keys.is_unique
test = pd.read_csv(ROOM/'review_test_labels.csv')
indices = keys.get_indexer(test.key)
assert (indices >= 0).all() and len(test) == 684 and test.key.is_unique
manifest = pd.read_csv(ROOM/'photo_manifest.csv').set_index('key')
assert np.array_equal(manifest.loc[test.key, 'room'], test.reviewed)
similarity = data['similarity'][indices, :len(PROMPTS)]
winning = np.array(PROMPTS)[similarity.argmax(axis=1)]
prediction = np.where(np.isin(winning, LABELS[:3]), winning, 'other')
result = test.rename(columns={'predicted':'trained_classifier_prediction'}).copy()
result['clip_top_room_prompt'] = winning
result['clip_prediction'] = prediction
result.to_csv(HERE/'Held-out CLIP room predictions.csv', index=False)
report = pd.DataFrame(classification_report(test.reviewed, prediction,
                     labels=LABELS, output_dict=True, zero_division=0)).T
report.to_csv(HERE/'CLIP room metrics.csv')
confusion = pd.DataFrame(confusion_matrix(test.reviewed, prediction, labels=LABELS),
                         index=LABELS, columns=LABELS)
confusion.to_csv(HERE/'CLIP room confusion.csv', index_label='Reviewed label')
summary = dict(photos=len(test), properties=int(test.key.str.split('_').str[0].nunique()),
               correct=int((test.reviewed == prediction).sum()),
               accuracy=accuracy_score(test.reviewed, prediction),
               trained_classifier_correct=int((test.reviewed == test.predicted).sum()),
               trained_classifier_accuracy=accuracy_score(test.reviewed, test.predicted),
               macro_f1=report.loc['macro avg','f1-score'],
               method='Argmax of the nine archived fixed CLIP room prompts, collapsed to four reviewed classes')
(HERE/'Summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
print(confusion.to_string())
print(report.loc[LABELS, ['recall','support']].to_string())

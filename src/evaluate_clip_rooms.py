"""Check freshly computed CLIP room scores against the reviewed reference labels for all 1,827 photos in the final cohort."""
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
# The reviewed labels were assigned with ChatGPT and are not independently verified expert labels.
test = pd.read_csv(ROOM/'room_labels.csv')
# Match reference labels to newly computed photo scores by photo ID.
indices = keys.get_indexer(test.key)
assert (indices >= 0).all() and len(test) == 1827 and test.key.is_unique
similarity = data['similarity'][indices, :len(PROMPTS)]
# Select the highest-scoring room phrase and group all remaining room types as other.
winning = np.array(PROMPTS)[similarity.argmax(axis=1)]
prediction = np.where(np.isin(winning, LABELS[:3]), winning, 'other')
result = test.copy()
result['clip_top_room_prompt'] = winning
result['clip_prediction'] = prediction
result.to_csv(HERE/'CLIP room predictions.csv', index=False)
# Measure agreement with the reference labels and count each type of classification error.
report = pd.DataFrame(classification_report(test.reviewed, prediction,
                     labels=LABELS, output_dict=True, zero_division=0)).T
report.to_csv(HERE/'CLIP room metrics.csv')
confusion = pd.DataFrame(confusion_matrix(test.reviewed, prediction, labels=LABELS),
                         index=LABELS, columns=LABELS)
confusion.to_csv(HERE/'CLIP room confusion.csv', index_label='Reviewed label')
summary = dict(photos=len(test), properties=int(test.key.str.split('_').str[0].nunique()),
               correct=int((test.reviewed == prediction).sum()),
               accuracy=accuracy_score(test.reviewed, prediction),
               macro_f1=report.loc['macro avg','f1-score'],
               evaluation='All 1,827 photos from 150 homes; reference labels assigned with ChatGPT, not independent expert ground truth',
               method='Argmax of the nine fixed CLIP room prompts, collapsed to four reviewed classes')
(HERE/'Summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
print(confusion.to_string())
print(report.loc[LABELS, ['recall','support']].to_string())

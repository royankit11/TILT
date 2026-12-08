"""Read saved LIWC scores for a specified collection and run."""


def fetch_snapshot(db, collection, run_id, questions_by_model):
    """Read only known response documents; no question reads or collection scans."""
    refs = []
    lookup = {}
    for model, questions in questions_by_model.items():
        for question_id in questions:
            ref = db.collection(collection).document(question_id).collection('responses').document(f'{model}__{run_id}')
            refs.append(ref)
            lookup[ref.path] = (model, question_id)
    rows = []
    for offset in range(0, len(refs), 100):
        for snapshot in db.get_all(refs[offset:offset + 100], field_paths=[
                'model_id', 'run_id', 'status', 'liwc', 'finish_reason', 'batch_id']):
            model, question_id = lookup[snapshot.reference.path]
            rows.append({'model': model, 'question_id': question_id,
                         'data': snapshot.to_dict() if snapshot.exists else None})
    if len(rows) != len(refs):
        raise ValueError('Incomplete Firebase snapshot; retry with --refresh')
    return rows

"""Structural predictor and validation-selected readout for staged FORTE training."""
import numpy as np
from sklearn.metrics import roc_auc_score


def reference_rank(values, reference):
    """Fixed midrank ECDF: predictions do not depend on inference batch contents."""
    values, reference = np.asarray(values), np.asarray(reference)
    if values.ndim != 2 or reference.ndim != 2 or values.shape[1] != reference.shape[1]:
        raise ValueError('Rank matrices must have matching task dimensions')
    if len(reference) < 2 or not np.isfinite(values).all() or not np.isfinite(reference).all():
        raise ValueError('Finite scores and at least two reference molecules required')
    out = np.empty(values.shape, dtype=float)
    for task in range(values.shape[1]):
        ref = np.sort(reference[:, task])
        left = np.searchsorted(ref, values[:, task], side='left')
        right = np.searchsorted(ref, values[:, task], side='right')
        out[:, task] = np.clip((left + right - 1) / (2 * (len(ref) - 1)), 0, 1)
    return out


def positive_probability(model, features):
    # Fixed tree accumulation order prevents parallel summation from moving an
    # otherwise identical probability across a stored ECDF boundary.
    model.steps[-1][1].n_jobs = 1
    probabilities = model.predict_proba(features)
    classes = np.asarray(model.classes_)
    index = np.flatnonzero(classes == 1)
    return probabilities[:, index[0]] if len(index) else np.zeros(len(features))


class BoostReadout:
    """Three-seed structural branch, followed by taskwise score fusion.

    The caller trains/selects the neural FORTE checkpoint first. Trees see only
    outer-training labels; fusion sees only validation labels. This is staged
    training, not differentiable joint training or an extra routed teacher.
    """

    def __init__(self, trees=500, seeds=(0, 1, 2), jobs=2):
        self.trees, self.seeds, self.jobs = trees, tuple(seeds), jobs

    def fit_structure(self, features, labels, on_task=None):
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        features, labels = np.asarray(features), np.asarray(labels)
        if len(features) != len(labels) or not np.isin(labels, [-1, 0, 1]).all():
            raise ValueError('Expected aligned training rows with -1/0/1 labels')
        self.models = []
        for seed in self.seeds:
            models = []
            for task in range(labels.shape[1]):
                keep = labels[:, task] != -1
                if not keep.any():
                    raise ValueError('No observed training labels for task %d' % task)
                model = make_pipeline(SimpleImputer(strategy='median'),
                    StandardScaler(with_mean=False), ExtraTreesClassifier(
                        n_estimators=self.trees, class_weight='balanced',
                        max_features='sqrt', min_samples_leaf=1,
                        random_state=seed + task, n_jobs=self.jobs))
                model.fit(features[keep], labels[keep, task])
                models.append(model)
                if on_task is not None:
                    on_task(seed, task, model)
            self.models.append(models)
        return self

    def structure_predictions(self, features):
        return np.stack([np.column_stack([positive_probability(m, features) for m in models])
                         for models in self.models])


def choose_alpha(neural,structural_predictions,labels,availability=None):
    availability=np.ones(len(neural),dtype=bool) if availability is None else np.asarray(availability,dtype=bool)
    nr=reference_rank(neural,neural)
    sr=np.mean([reference_rank(p[availability],p[availability]) for p in structural_predictions],axis=0)
    alpha=np.zeros(labels.shape[1]);status=[]
    for task in range(labels.shape[1]):
        keep=labels[:,task]!=-1
        if len(np.unique(labels[keep,task]))<2:
            status.append('structure_only_no_two_class_validation');continue
        grid=np.arange(11)/10
        values=[]
        for a in grid:
            candidate=nr[:,task].copy()
            candidate[availability]=a*nr[availability,task]+(1-a)*sr[:,task]
            values.append(roc_auc_score(labels[keep,task],candidate[keep]))
        alpha[task]=grid[int(np.argmax(values))];status.append('validation_auc')
    return alpha,status


def fuse(neural,neural_reference,structural,structure_reference,alpha,availability=None,reference_availability=None):
    availability=np.ones(len(neural),dtype=bool) if availability is None else np.asarray(availability,dtype=bool)
    reference_availability=np.ones(len(neural_reference),dtype=bool) if reference_availability is None else np.asarray(reference_availability,dtype=bool)
    nr=reference_rank(neural,neural_reference)
    sr=np.mean([reference_rank(p[availability],ref[reference_availability]) for p,ref in zip(structural,structure_reference)],axis=0)
    result=nr.copy();result[availability]=alpha*nr[availability]+(1-alpha)*sr
    return result

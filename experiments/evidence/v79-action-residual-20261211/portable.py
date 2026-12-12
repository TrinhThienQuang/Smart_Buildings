"""NumPy inference for the frozen numeric histogram gradient-boosted model."""
import numpy as np


def predict(model, features):
    features = np.asarray(features, dtype=np.float32)
    values = np.full(len(features),model['baseline'],dtype=float)
    for tree in model['trees']:
        nodes = np.zeros(len(features),dtype=np.int32)
        leaf = np.asarray(tree['is_leaf'],dtype=bool)
        left = np.asarray(tree['left'],dtype=np.int32)
        right = np.asarray(tree['right'],dtype=np.int32)
        missing_left = np.asarray(tree['missing_go_to_left'],dtype=bool)
        thresholds = np.asarray(tree['num_threshold'])
        indices = np.asarray(tree['feature_idx'],dtype=np.int32)
        while not leaf[nodes].all():
            rows = np.flatnonzero(~leaf[nodes])
            active = nodes[rows]
            current = features[rows,indices[active]]
            take_left = np.where(np.isnan(current),missing_left[active],current<=thresholds[active])
            nodes[rows] = np.where(take_left,left[active],right[active])
        values += np.asarray(tree['value'])[nodes]
    return values

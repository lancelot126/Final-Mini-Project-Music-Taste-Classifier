import numpy as np


def accuracy(y, p):
    return float(np.mean(y == p))


def confusion_matrix(y, p, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y, p), 1)          # rows = true, cols = predicted
    return cm


def per_class_prf(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return prec, rec, f1


def macro_f1(y, p, n_classes):
    return float(per_class_prf(confusion_matrix(y, p, n_classes))[2].mean())

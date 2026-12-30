def confusion_matrix(data):
    tp = fn = fp = tn = 0

    for y_true, y_pred in data:
        if y_true == 1:
            if y_pred == 1:
                tp += 1
            else:
                fn += 1
        else:
            if y_pred == 1:
                fp += 1
            else:
                tn += 1

    return [[tp, fn], [fp, tn]]
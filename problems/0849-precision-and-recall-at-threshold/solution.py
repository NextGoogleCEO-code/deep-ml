def precision_recall_at_threshold(y_true, y_scores, threshold):
    tp = fp = fn = 0

    for actual, score in zip(y_true, y_scores):
        predicted = 1 if score >= threshold else 0

        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return [round(float(precision), 4), round(float(recall), 4)]
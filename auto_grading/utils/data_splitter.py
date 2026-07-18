from sklearn.model_selection import train_test_split


def categorize_score(score):
    if score is None:
        return 0
    try:
        score_value = float(score)
    except (TypeError, ValueError):
        return 0
    return int(round(min(max(score_value, 0.0), 4.0)))


def split_data(data, test_size=0.15, val_size=0.15):
    scores = [categorize_score(item.get("score", item.get("Adjusted Human Score", 0))) for item in data]
    gpt_scores = [categorize_score(item.get("Adjusted LLM Score", item.get("LLM Score", 0))) for item in data]

    if len(set(scores)) > 1:
        train_val, test, _, _, _, _ = train_test_split(
            data,
            scores,
            gpt_scores,
            test_size=test_size,
            stratify=scores,
            random_state=42,
        )
    else:
        train_val, test, _, _, _, _ = train_test_split(
            data,
            scores,
            gpt_scores,
            test_size=test_size,
            random_state=42,
        )

    remaining_size = 1.0 - test_size
    val_fraction = val_size / remaining_size
    train_val_scores = [categorize_score(item.get("score", item.get("Adjusted Human Score", 0))) for item in train_val]

    if len(set(train_val_scores)) > 1:
        train, val, _, _ = train_test_split(
            train_val,
            train_val_scores,
            test_size=val_fraction,
            stratify=train_val_scores,
            random_state=42,
        )
    else:
        train, val, _, _ = train_test_split(
            train_val,
            train_val_scores,
            test_size=val_fraction,
            random_state=42,
        )

    return train, val, test
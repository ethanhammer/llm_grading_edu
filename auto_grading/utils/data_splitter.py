from sklearn.model_selection import train_test_split

def categorize_score(score):
    if score < 1:
        return 0  # Very Low
    elif 1 <= score < 1.5:
        return 1  # Low
    elif 1.5 <= score < 2.5:
        return 2  # Medium
    else:
        return 3  # High

def split_data(data, test_size=0.2):
    # print("Sample data:", data[:5]) 
    # print("Sample score:", [item["score"] for item in data])
    # print("Keys in first item:", list(data[0].keys()))
    # Fix the syntax error in the commented code:
    # print("Sample gpt score:", [item.get("Gpt Score") for item in data[:5]])
    
    scores = [categorize_score(item.get("score", item.get("score", 0))) for item in data]
    # The nested get() call looks redundant - might be a mistake
    return train_test_split(data, scores, test_size=test_size, stratify=scores, random_state=42)
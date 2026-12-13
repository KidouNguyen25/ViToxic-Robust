import json

LABELS = ("CLEAN", "OFFENSIVE", "HATE")


def run():
    from sklearn import __version__
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC
    from sklearn.metrics import f1_score, recall_score

    train = ["alpha calm", "alpha quiet", "beta rude", "beta harsh",
             "gamma group", "gamma identity"]
    gold = list(label for label in LABELS for _ in range(2))
    dev = ["alpha calm dev", "beta rude dev", "gamma group dev"]
    candidates = []
    for weight in (None, "balanced"):
        model = Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=False)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=False)),
            ])),
            ("classifier", LinearSVC(class_weight=weight, random_state=42)),
        ])
        model.fit(train, gold)
        pred = model.predict(dev)
        score = f1_score(LABELS, pred, labels=LABELS, average="macro", zero_division=0)
        candidates.append((score, weight, model))
    score, weight, model = max(candidates, key=lambda item: item[0])
    assert "dev" not in model.named_steps["features"].transformer_list[0][1].vocabulary_
    test = ["alpha quiet test", "beta harsh test", "gamma identity test"]
    pred = model.predict(test)
    return {"scope": "synthetic_only", "seed": 42, "sklearn": __version__,
            "selected_weight": weight, "dev_macro_f1": score,
            "test_macro_f1": f1_score(LABELS, pred, labels=LABELS, average="macro", zero_division=0),
            "test_hate_recall": recall_score(LABELS, pred, labels=["HATE"], average="macro", zero_division=0),
            "predictions": [dict(example_id=f"synthetic-{i}", gold_label=g,
                                 predicted_label=str(p), model_name="tfidf_linear_svm",
                                 split="test", seed=42)
                            for i, (g, p) in enumerate(zip(LABELS, pred))]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

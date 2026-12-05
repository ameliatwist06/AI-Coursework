from data_loader import load_data
from knn import KNN          # use classifiers.knn if your folder needs it
from evaluation import evaluate, confusion

X_train, X_test, y_train, y_test = load_data()
model = KNN(k=1).fit(X_train, y_train)
preds = model.predict(X_test)
probs = model.predict_proba(X_test)

scores = evaluate(y_test, preds, probs, model.classes_)
for name, value in scores.items():
    print(f"{name:14s} {value:.3f}")

print("hand-calculated accuracy:",
      round(sum(p == t for p, t in zip(preds, y_test)) / len(y_test), 3))
cm = confusion(y_test, preds, model.classes_)
print("confusion matrix shape:", cm.shape, "| total counted:", cm.sum())
from data_loader import load_data
from knn import KNN

X_train, X_test, y_train, y_test = load_data()
print("train size:", len(X_train), "| test size:", len(X_test))

model = KNN(k=1, metric="euclidean", weights="uniform")
model.fit(X_train, y_train)

predictions = model.predict(X_test)
correct = sum(p == t for p, t in zip(predictions, y_test))
print("accuracy:", round(correct / len(y_test), 3))

print("\nfirst 20 predictions vs truth:")
for p, t in list(zip(predictions, y_test))[:20]:
    print(" ", p, "|", t, "" if p == t else " <-- wrong")

probs = model.predict_proba(X_test[:1])[0]
print("\nclasses_:", model.classes_)
print("probabilities for first test sample (non-zero only):")
for c, pr in zip(model.classes_, probs):
    if pr > 0:
        print(" ", c, round(pr, 2))
print("probabilities sum to:", round(sum(probs), 6))
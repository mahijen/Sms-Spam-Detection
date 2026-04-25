import pickle

# Load saved files
try:
    tfidf = pickle.load(open("vectorizer.pkl", "rb"))
    model = pickle.load(open("model.pkl", "rb"))

    print("✅ vectorizer.pkl loaded successfully")
    print("✅ model.pkl loaded successfully")

    print("\nModel Type:", type(model))
    print("Vectorizer Type:", type(tfidf))

    # Test message
    sample_text = ["Congratulations! You won a free lottery ticket"]

    # Transform text using vectorizer
    transformed_text = tfidf.transform(sample_text)

    # Predict using model
    prediction = model.predict(transformed_text)

    print("\n✅ Prediction successful")
    print("Prediction Output:", prediction)

    if prediction[0] == 0:
        print("Result: HAM 🟢")
    else:
        print("Result: SPAM 🔴")

except Exception as e:
    print("\n❌ Error found:")
    print(e)
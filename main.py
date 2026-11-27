# main.py

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():

    # Step 1: Prepare the data
    X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")

    # Step 2: Train the model
    model = train_model(X_train, y_train)

    # Step 3: Evaluate the model
    evaluate_model(model, X_test, y_test)

    # Step 4: Save the model
    save_model(model, "classifier.joblib")

    # Step 5: Load the saved model
    loaded_model = load_model("classifier.joblib")

    # Test the loaded model
    predictions = loaded_model.predict(X_test)

    print("\nFirst 10 predictions:")
    print(predictions[:10])


if __name__ == "__main__":
    main()

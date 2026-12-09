
import argparse
import joblib
import numpy as np


MODEL_PATH = "models/model.joblib"

FEATURE_NAMES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline"
]

CLASS_NAMES = ["class_0", "class_1", "class_2"]



def load_model():

    model = joblib.load(MODEL_PATH)

    return model



def validate_input(values):


    if len(values) != 13:
        raise ValueError(
            "Exactly 13 chemical measurements are required."
        )

    #to array
    try:
        sample = np.asarray(values, dtype=float)
    except (ValueError, TypeError):
        raise ValueError(
            "All 13 measurements must be numerical."
        )

    # Check for NaN and infinite values
    if not np.all(np.isfinite(sample)):
        raise ValueError(
            "Input cannot contain NaN or infinite values."
        )


    return sample.reshape(1, 13)


#prediction

def predict_cultivar(values):

    
    sample = validate_input(values)

    
    model = load_model()

    
    prediction = model.predict(sample)[0]

    
    probabilities = model.predict_proba(sample)[0]

    return prediction, probabilities




def main():

    parser = argparse.ArgumentParser(
        description="Wine Cultivar Classification"
    )

    parser.add_argument(
        "measurements",
        nargs="+",
        type=float,
        help="Provide exactly 13 chemical measurements in the required order."
    )

    args = parser.parse_args()

    try:

        # Get prediction
        prediction, probabilities = predict_cultivar(
            args.measurements
        )

        # Display results
        print("\nWINE CULTIVAR PREDICTION")
        print("-----------------------")

        print("Predicted cultivar ID:", prediction)

        print("\nClass probabilities:")

        for class_id, probability in enumerate(probabilities):

            print(
                f"{CLASS_NAMES[class_id]}: "
                f"{probability * 100:.2f}%"
            )

        print("\nPrediction completed successfully.")

    except (ValueError, FileNotFoundError) as error:

        print("Error:", error)


if __name__ == "__main__":
    main()

from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import re

app = Flask(__name__)

# Load trained model
model = joblib.load("logistic_regression_model.joblib")

# Example medians (replace with your real values)
s_no_median = 100
cgst_rate_median = 9
sgst_utgst_rate_median = 9
igst_rate_median = 18

categorical_cols_goods = [
    'Schedules',
    'Chapter Heading Subheading Tariff item',
    'Description of Goods'
]

categorical_cols_services = [
    'Chapter Section or Heading',
    'Description of Service',
    'Condition'
]

# Example training columns (must match model training columns)
all_unique_columns = joblib.load("model_columns.joblib")


# -------- Column Cleaning Function --------

def clean_column_names_robust_input(df):
    cols = df.columns
    new_cols = []

    for col in cols:
        new_col = re.sub(r'[^a-zA-Z0-9\s]', '', col)
        new_col = re.sub(r'\n|\r', '', new_col)
        new_col = re.sub(r'\s+', ' ', new_col)
        new_col = new_col.strip()
        new_cols.append(new_col)

    df.columns = new_cols
    return df


# -------- Preprocess Input --------

def preprocess_input(input_data: dict, is_goods_data=True):

    input_df = pd.DataFrame([input_data])
    input_df = clean_column_names_robust_input(input_df)

    # Handle S No
    if 'S No' in input_df.columns:
        input_df['S No'] = pd.to_numeric(input_df['S No'], errors='coerce')
        input_df['S No'].fillna(s_no_median, inplace=True)
    else:
        input_df['S No'] = s_no_median

    # Rate columns
    rate_cols = {
        'CGST Rate': cgst_rate_median,
        'SGST UTGST Rate': sgst_utgst_rate_median,
        'IGST Rate': igst_rate_median
    }

    for col, median_val in rate_cols.items():
        if col in input_df.columns:
            input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
            input_df[col].fillna(median_val, inplace=True)
        else:
            input_df[col] = median_val

    # Compensation Cess
    if 'Compensation Cess' in input_df.columns:
        input_df['Has_Compensation_Cess'] = input_df['Compensation Cess'].apply(
            lambda x: 0 if pd.isna(x) or x in ['NIL', 'Nil'] else 1
        )
        input_df.drop('Compensation Cess', axis=1, inplace=True)
    else:
        input_df['Has_Compensation_Cess'] = 0

    # Fill missing descriptions
    desc_cols = [
        'Description of Goods',
        'Chapter Heading Subheading Tariff item',
        'Description of Service',
        'Condition',
        'Chapter Section or Heading'
    ]

    for col in desc_cols:
        if col not in input_df.columns:
            input_df[col] = "UNKNOWN"
        else:
            input_df[col].fillna("UNKNOWN", inplace=True)

    # One hot encoding
    if is_goods_data:
        input_df = pd.get_dummies(input_df, columns=categorical_cols_goods)
    else:
        input_df = pd.get_dummies(input_df, columns=categorical_cols_services)

    input_df = clean_column_names_robust_input(input_df)

    # Align columns
    aligned_input = pd.DataFrame(columns=all_unique_columns)
    aligned_input.loc[0] = 0

    for col in input_df.columns:
        if col in aligned_input.columns:
            aligned_input[col] = input_df[col]

    return aligned_input


# -------- Prediction API --------

@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    processed = preprocess_input(data)

    prediction = model.predict(processed)[0]

    return jsonify({
        "prediction": str(prediction)
    })


# -------- Run Server --------

if __name__ == "__main__":
    app.run(debug=True)

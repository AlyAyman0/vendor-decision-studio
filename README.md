# Vendor Decision Studio

A Streamlit decision support system that compares suppliers using two methods on the same decision matrix:

1. **Weighted Decision Matrix**: min-max scales every criterion to 0–1, reverses cost criteria, multiplies by normalized weights, and sums the contributions.
2. **TOPSIS**: vector-normalizes the matrix, applies normalized weights, calculates distances to ideal and anti-ideal profiles, and ranks by relative closeness.

The starter scenario is a fictional supplier selection example. Replace every supplier, score, criterion, weight, and direction with your own data before using the recommendation.

## Features

- Editable alternatives and numeric criteria, with rows you can add or remove.
- Editable weights and Cost/Benefit direction for each criterion.
- Upload your own CSV matrix or start from the included sample.
- Automatic validation and recalculation as inputs change.
- Side-by-side score chart, rankings, winner agreement indicator, calculation detail tables, and CSV export.
- Explanation of the algorithms and how to interpret differences between them.

## Run locally

Use Python 3.10 or newer. In a terminal opened in this folder:

```bash
python -m venv .venv
```

Activate the environment, then install and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## CSV format

The first column must contain unique alternative names. Every other column is a numeric criterion. Example:

```csv
Alternative,Cost,Quality,Delivery days
Supplier A,9400,8.4,12
Supplier B,10100,9.2,9
```

After uploading, inspect the default equal weights and Benefit directions, then change them to fit your decision. Scores must be zero or greater. Use one consistent unit per criterion.

## Publish from your own GitHub account

1. Sign in to GitHub with the account you want to use and create a new **public** repository (for example, `vendor-decision-studio`). Do not initialize it with extra files.
2. Add the files in this folder to that repository and push them using GitHub's upload flow or Git.
3. Sign in to Streamlit Community Cloud with the same GitHub account and grant it access to the repository.
4. Create an app, select the repository and branch, set the main file path to `app.py`, then deploy.
5. Streamlit will install packages from `requirements.txt`. Open the published app and try the sample data.

You will need to complete the GitHub and Streamlit sign-in steps yourself. This project does not contain credentials, tokens, or account-specific configuration. Keep real supplier or commercially sensitive data out of a public repository.

## Method notes

- Decision Matrix scores depend on the alternatives currently in the table because min-max normalization uses each criterion's observed minimum and maximum.
- TOPSIS also ranks against ideal and anti-ideal points built from the current alternatives.
- A zero-range criterion gives every alternative the same normalized Decision Matrix value. It cannot distinguish alternatives.
- The current implementation accepts non-negative numeric values and positive total weight. Qualitative judgments should be converted to a clearly defined numeric scale before entry.
- The result is a decision aid. Check the underlying data, mandatory requirements, and business context before choosing a supplier.

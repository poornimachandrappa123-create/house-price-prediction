# House Price Prediction

Predicts the sale price of a house from 79 features (size, quality, age, neighborhood and more), and explains which features drive the price.

## Project overview
- **Data:** 1,460 houses from Ames, Iowa (the Ames Housing dataset, as used in the Kaggle "House Prices: Advanced Regression Techniques" competition)
- **Problem type:** regression (predict a price)
- **Notebook:** `House_Price_Prediction.ipynb` (analysis report, cleaning, feature engineering, modeling, model comparison, feature-to-price analysis, buyer suggestions, challenges report)

## What I did
- Found that the price is right-skewed (skewness 1.88) and predicted the **log of the price** (skewness 0.12), converting back to dollars at the end
- Removed 2 clear outliers: houses over 4,000 sq ft that sold for under 300,000 dollars
- Noticed that many "missing" values mean the feature does not exist (no pool, no garage), and filled them with `None` instead of guessing
- Created features such as total square footage, house age, total bathrooms and has-garage flags (`TotalSF` became the most correlated feature, at 0.83)
- Split the data **before** filling the remaining gaps, using training statistics only, to avoid data leakage
- Converted 16 ordered ratings (Excellent, Good, Average...) to numbers, one-hot encoded 28 other categorical columns, and log-transformed 18 skewed columns
- Compared 6 models with 5-fold cross-validation, tuned the best ones with grid search, and chose the final model by cross-validation, not by the test set

## Results (292 unseen houses)
| Model | R² | Mean absolute error | Average error |
|---|---|---|---|
| Ridge (tuned) | 0.919 | 14,066 | 8.4% |
| Lasso (tuned) | 0.925 | 13,891 | 8.2% |
| Gradient Boosting (tuned) | 0.923 | 13,669 | 8.1% |
| **Blend (Lasso + Gradient Boosting)** | **0.930** | **12,924** | **7.7%** |

- Cross-validated RMSE on the log price: Lasso 0.113, Ridge 0.114, Gradient Boosting 0.118, Random Forest 0.131, plain Linear Regression 0.152, and 0.396 for a model that always predicts the average price
- 75.7% of test houses were predicted within 10% of the real price, and 93.2% within 20%

## What drives the price
- Total living space (`TotalSF`, `GrLivArea`) and overall quality (`OverallQual`) matter most in both the Lasso and Gradient Boosting models
- Then bathrooms, kitchen quality, garage size and neighborhood
- Older houses are cheaper, and commercial zoning or being next to a main road or railroad lowers the price
- Lasso kept 101 of 260 features

## Suggestions for buyers (from the analysis)
- Lowest price per square foot: SWISU, IDOTRR and OldTown (mostly older, average-quality houses)
- Similar quality for less: Gilbert, Timber and NoRidge cost less per square foot than CollgCr, NridgHt and StoneBr at the same quality
- A fair-price check compares an asking price with the model's estimate: a large gap is a reason to ask questions or inspect, not a guarantee

## Limitations
- Only 1,458 houses from one city, so the model should not be used for other markets
- The test set has 292 houses, so the scores are approximate
- The largest errors (about 20 to 24%) happen on unusual houses
- Feature effects are associations in this data, not proven causes

## Tools
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn

## How to run
1. Download the training data from the Kaggle competition page and save it as `data.csv` in the same folder as the notebook
2. Open the notebook in Jupyter and run the cells from top to bottom

The dataset is not included in this repository.

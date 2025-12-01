# Lead Classifier

A simple machine learning project for classifying customer leads based on behavioral data. This tool uses logistic regression to predict conversion probabilities and categorizes leads into Hot, Warm, or Cold, providing actionable recommendations for sales teams.

## Features

- **Data Simulation**: Generates synthetic customer data including age, time on site, price page access, chatbot interactions, and purchase history.
- **Model Training**: Trains a logistic regression model to predict lead conversion.
- **Lead Classification**: Classifies leads based on predicted probabilities:
  - Hot Lead: Probability >= 0.7
  - Warm Lead: Probability >= 0.4
  - Cold Lead: Probability < 0.4
- **Recommendations**: Suggests actions like immediate contact, follow-up emails, or nurturing campaigns.
- **Evaluation Metrics**: Displays accuracy and F1 score for model performance.

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/DMaia-afk/Lead-Classifier.git
   cd Lead-Classifier
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv env312
   # On Windows:
   .\env312\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script to train the model and see lead classifications:

```bash
python main.py
```

The script will output:
- Model accuracy and F1 score
- Top 10 lead classifications with probabilities and recommended actions

## Requirements

- Python 3.12+
- Libraries: pandas, numpy, scikit-learn (see `requirements.txt`)

## Project Structure

- `main.py`: Main script containing data simulation, model training, classification, and recommendations.
- `requirements.txt`: List of required Python packages.
- `README.md`: This file.

## Using Real Data

To use your own customer data instead of simulated data:

1. **Prepare your dataset**: Create a CSV file with the following columns (case-sensitive):
   - `Age`: Integer, customer's age.
   - `Time_on_site`: Integer, minutes spent on the site.
   - `access_pricepage`: Integer (0 or 1), whether the customer accessed the price page.
   - `interactions_chatbot`: Integer, number of chatbot interactions.
   - `history_of_purchases`: Integer, total purchase history value.
   - `Converted`: Integer (0 or 1), target variable indicating if the lead converted.

   Example CSV structure:
   ```
   Age,Time_on_site,access_pricepage,interactions_chatbot,history_of_purchases,Converted
   25,15,1,3,500,0
   35,30,0,7,1500,1
   ...
   ```

2. **Modify `main.py`**:
   - Replace the "Dataset simulation" section with code to load your data:
     ```python
     # Instead of the simulated df, load your CSV:
     df = pd.read_csv('path/to/your/data.csv')
     ```
     Place this right after the imports, before the preprocessing section.

   - Ensure your data types match: Convert columns to int if necessary (e.g., `df['Age'] = df['Age'].astype(int)`).

   - If your column names differ, rename them to match the expected names using `df.rename(columns={'old_name': 'new_name'}, inplace=True)`.

3. **Run the script**: After modifications, execute `python main.py` as usual. The model will train on your real data and provide classifications.

**Note**: Clean your data beforehand (handle missing values, outliers) for best results. The model assumes binary features for `access_pricepage` and `Converted`.

## License

This project is open-source. Feel free to use and modify it for your needs.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# ==============================
# ======Dataset simulation======
# ==============================

np.random.seed(42)
n = 1000

df = pd.DataFrame({
    'Age': np.random.randint(18, 65, n),
    'Time_on_site': np.random.randint(1, 40, n),
    'access_pricepage': np.random.randint(0, 2, n),
    'interactions_chatbot': np.random.randint(0, 15, n),
    'history_of_purchases': np.random.randint(0, 5000, n),
})

# Create a target with some minimal logic.

df['Converted'] = np.where(
    (df['Time_on_site'] > 20).astype(int) &
    (df['access_pricepage'] == 1).astype(int) &
    (df['interactions_chatbot'] > 5).astype(int) &
    (df['history_of_purchases'] > 1000).astype(int),
    1,
    0
)

# ==============================
# ========Preprocessing=========
# ==============================

x = df.drop('Converted', axis=1)
y = df['Converted']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# ==============================
# ======Model Training==========
# ==============================

model = LogisticRegression(max_iter=200)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# ==============================
# =====Leads Classification=====
# ==============================

probabilities = model.predict_proba(x_test)[:, 1]

def classify_lead(prob):
    if prob >= 0.7:
        return 'Hot Lead'
    elif prob >= 0.4:
        return 'Warm Lead'
    else:
        return 'Cold Lead'
    
lead_classification = [classify_lead(prob) for prob in probabilities]

# ==============================
# ====Recomendation System======
# ==============================

def recommend_action(lead_type):
    if lead_type == 'Hot Lead':
        return 'Contact Immediately'
    elif lead_type == 'Warm Lead':
        return 'Send Follow-up Email'
    else:
        return 'Add to Nurturing Campaign'
    
recommendations = [recommend_action(lead) for lead in lead_classification]

# ==============================
# ======Output Results==========
# ==============================

results = pd.DataFrame({
    'Predicted_Probability': probabilities,
    'Lead_Classification': lead_classification,
    'Recommended_Action': recommendations
})
print("\nTop 10 Lead Classifications and Recommendations:\n")
print(results.head(10))
print("\n", "="*90, "\n")
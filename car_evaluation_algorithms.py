# ============================================================
# CPU5006: Artificial Intelligence - Assessment 1
# Rule-Based AI: Car Evaluation Dataset
# Algorithms: (1) Decision Tree  |  (2) If-Then Rule-Based Expert System
# Dataset: UCI Car Evaluation Dataset (1,727 records)
# ============================================================

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ============================================================
# 1. LOAD AND PREPARE DATA
# ============================================================

# Load the dataset (no header row in the original file)
df = pd.read_csv('car evaluation_with.csv', header=None)
df.columns = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df['class'].value_counts())
print("\nSample data:")
print(df.head())

# ============================================================
# 2. ALGORITHM 1 — DECISION TREE CLASSIFIER
# Note: Decision Tree is a rule-based algorithm. It learns a
# set of if-then rules from data by splitting on features
# that best separate the classes (using Gini impurity).
# ============================================================

# Encode categorical features as numbers for scikit-learn
le = {}
df_encoded = df.copy()
for col in df.columns:
    le[col] = LabelEncoder()
    df_encoded[col] = le[col].fit_transform(df[col])

X = df_encoded.drop('class', axis=1)
y = df_encoded['class']

# 80/20 train-test split with fixed random seed for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the Decision Tree
# max_depth=8 chosen after manual tuning to avoid overfitting
dt_model = DecisionTreeClassifier(random_state=42, max_depth=8)
dt_model.fit(X_train, y_train)

# Predict and evaluate
y_pred_dt = dt_model.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)

print("\n" + "=" * 55)
print("ALGORITHM 1: DECISION TREE")
print("=" * 55)
print(f"Accuracy:  {acc_dt * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt, target_names=le['class'].classes_))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_dt))

# Feature importances (which attributes matter most)
print("\nFeature Importances:")
importances = sorted(
    zip(X.columns, dt_model.feature_importances_),
    key=lambda x: -x[1]
)
for feat, imp in importances:
    print(f"  {feat:12s}: {imp:.4f}")

# ============================================================
# 3. ALGORITHM 2 — IF-THEN RULE-BASED EXPERT SYSTEM
# This system uses hand-crafted domain rules written as
# explicit if-then conditions. No learning from data occurs.
# Rules are ordered by priority (most specific first).
# ============================================================

def classify_car_rules(row):
    """
    Expert rule system for car evaluation.
    Rules are applied in priority order:
      1. Hard rejection rules (safety and capacity constraints)
      2. Very good classification rules
      3. Good classification rules
      4. Acceptable classification rules
      5. Default: unacceptable
    """
    buying   = row['buying']
    maint    = row['maint']
    safety   = row['safety']
    persons  = str(row['persons'])
    lug_boot = row['lug_boot']

    # --- PRIORITY 1: Hard rejection rules ---
    # A car is always unacceptable if safety is low
    if safety == 'low':
        return 'unacc'
    # A car that only seats 2 cannot carry a family — unacceptable
    if persons == '2':
        return 'unacc'
    # Both buying and maintenance very high is financially unacceptable
    if buying == 'vhigh' and maint == 'vhigh':
        return 'unacc'

    # --- PRIORITY 2: Very good rules ---
    # Low cost, high safety, big boot = best combination
    if safety == 'high' and buying in ['low', 'med'] and maint in ['low', 'med'] and lug_boot == 'big':
        return 'vgood'
    if safety == 'high' and buying == 'low' and maint in ['low', 'med', 'high']:
        return 'vgood'

    # --- PRIORITY 3: Good rules ---
    if safety == 'high' and buying in ['low', 'med'] and maint in ['low', 'med', 'high']:
        return 'good'
    if safety in ['med', 'high'] and buying == 'low' and maint in ['low', 'med']:
        return 'good'

    # --- PRIORITY 4: Acceptable rules ---
    if safety in ['med', 'high'] and buying in ['med', 'high'] and maint in ['low', 'med']:
        return 'acc'
    if safety == 'med' and buying in ['low', 'med'] and maint in ['low', 'med', 'high']:
        return 'acc'
    if safety in ['med', 'high'] and buying in ['low', 'med', 'high'] and maint in ['low', 'med', 'high']:
        return 'acc'

    # --- DEFAULT ---
    return 'unacc'


# We use the same train/test split, but the rule system
# does NOT use X_train — it applies fixed rules directly
X_test_original = df.drop('class', axis=1).iloc[X_test.index]
y_test_original = df['class'].iloc[y_test.index]

y_pred_rb = X_test_original.apply(classify_car_rules, axis=1)
acc_rb = accuracy_score(y_test_original, y_pred_rb)

print("\n" + "=" * 55)
print("ALGORITHM 2: IF-THEN RULE-BASED EXPERT SYSTEM")
print("=" * 55)
print(f"Accuracy:  {acc_rb * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(
    y_test_original, y_pred_rb,
    labels=['acc', 'good', 'unacc', 'vgood']
))
print("Confusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test_original, y_pred_rb, labels=['acc', 'good', 'unacc', 'vgood']))

# ============================================================
# 4. COMPARISON SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("ALGORITHM COMPARISON SUMMARY")
print("=" * 55)
print(f"{'Algorithm':<35} {'Accuracy':>10}")
print("-" * 55)
print(f"{'Decision Tree (max_depth=8)':<35} {acc_dt * 100:>9.2f}%")
print(f"{'If-Then Rule-Based Expert System':<35} {acc_rb * 100:>9.2f}%")
print("=" * 55)

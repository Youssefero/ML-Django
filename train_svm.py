import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib


df = pd.read_csv("European_Airbnb_Price_Classification.csv")

X = df[['lat', 'lng', 'person_capacity', 'dist', 'bedrooms',
        'metro_dist', 'guest_satisfaction_overall', 'attr_index']]
y = df['recommend']

# Vérifier la distribution des classes
print("Distribution des classes :\n", y.value_counts())


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


#  Pipeline SVM

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', class_weight='balanced', probability=True))
])


#  GridSearch pour optimiser C et gamma

param_grid = {
    'svm__C': [1, 10, 50],
    'svm__gamma': ['scale', 'auto', 0.1, 0.01]
}

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid.fit(X_train, y_train)

print("Meilleurs paramètres :", grid.best_params_)


#  Évaluation sur le test set

y_pred = grid.predict(X_test)
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))
print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))


joblib.dump(grid.best_estimator_, "svm_model.pkl")
print("\nModèle SVM entraîné et sauvegardé avec succès !")

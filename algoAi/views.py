from django.shortcuts import render
import joblib
import os
import numpy as np


def home(request):
    return render(request, "index.html")

def decisionTreeReg_details(request):
    return render(request, "decisionTreeReg_details.html")
def decisionTreeReg_atelier(request):
  return render(request, 'decisionTreeReg_atelier.html')


def decisionTreeReg_tester(request):
  return render(request, 'decisionTreeReg_form.html')

def load_models(name):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models_ai')
    model_path = os.path.join(models_dir, name)
    ml_model = joblib.load(model_path)
    return ml_model

def decisionTreeReg_prediction(request):
    if request.method == 'POST':

        # 1) Récupération des champs envoyés par le formulaire
        nasdaq_open = request.POST.get('nasdaq_open')
        nasdaq_high = request.POST.get('nasdaq_high')
        nasdaq_low = request.POST.get('nasdaq_low')
        nasdaq_close = request.POST.get('nasdaq_close')

        oil_open = request.POST.get('oil_open')
        oil_high = request.POST.get('oil_high')
        oil_low = request.POST.get('oil_low')
        oil_close = request.POST.get('oil_close')

        gold_open = request.POST.get('gold_open')
        gold_high = request.POST.get('gold_high')
        gold_low = request.POST.get('gold_low')

        # Vérification si un champ est vide
        all_inputs = [
            nasdaq_open, nasdaq_high, nasdaq_low, nasdaq_close,
            oil_open, oil_high, oil_low, oil_close,
            gold_open, gold_high, gold_low
        ]



        # Conversion en float
        try:
            nasdaq_open = float(nasdaq_open)
            nasdaq_high = float(nasdaq_high)
            nasdaq_low = float(nasdaq_low)
            nasdaq_close = float(nasdaq_close)

            oil_open = float(oil_open)
            oil_high = float(oil_high)
            oil_low = float(oil_low)
            oil_close = float(oil_close)

            gold_open = float(gold_open)
            gold_high = float(gold_high)
            gold_low = float(gold_low)

        except ValueError:
            return HttpResponse("Erreur : vous devez entrer des valeurs numériques.")

        # 2) Construire les features EXACTES de ton modèle

        nasdaq_high_low = nasdaq_high - nasdaq_low
        oil_high_low = oil_high - oil_low
        gold_high_low = gold_high - gold_low

        features = [
            nasdaq_high_low,
            nasdaq_close,
            oil_open,
            oil_high_low,
            oil_close,
            gold_open,
            gold_high_low,
            gold_low,
            # gold_close est la target → on NE la met PAS
        ]

        # 3) Charger le modèle
        model = load_models('decision_tree_reg.pkl')

        # 4) Prédiction de gold_close
        prediction = model.predict([features])[0]

        # 5) Préparer le contexte pour la page résultat
        context = {
            'prediction': prediction,
            'initial_data': {
                'nasdaq_open': nasdaq_open,
                'nasdaq_high': nasdaq_high,
                'nasdaq_low': nasdaq_low,
                'nasdaq_close': nasdaq_close,
                'oil_open': oil_open,
                'oil_high': oil_high,
                'oil_low': oil_low,
                'oil_close': oil_close,
                'gold_open': gold_open,
                'gold_high': gold_high,
                'gold_low': gold_low,
            }
        }

        return render(request, 'decisionTreeReg_results.html', context)

    return render(request, 'decisionTreeReg_form.html')

def svm_atelier(request):
    return render(request, 'svm_atelier.html')



# ----------------- SVM CLASSIFICATION -----------------
def svm_classification_details(request):
    return render(request, 'SVM_details.html')

def svm_atelier(request):
    return render(request, 'svm_atelier.html')

def svm_tester(request):
    return render(request, 'SVM_form.html')

def svm_prediction(request):
    if request.method == 'POST':
        try:
            lat = float(request.POST.get('lat'))
            lng = float(request.POST.get('lng'))
            person_capacity = float(request.POST.get('person_capacity'))
            dist = float(request.POST.get('dist'))
            bedrooms = float(request.POST.get('bedrooms'))
            metro_dist = float(request.POST.get('metro_dist'))
            guest_satisfaction_overall = float(request.POST.get('guest_satisfaction_overall'))
            attr_index = float(request.POST.get('attr_index'))
        except:
            return HttpResponse("Erreur : Vérifiez les valeurs.")

        # Chargement correct
        model = joblib.load("svm_model.pkl")

        # Bon ordre
        features = [[
            lat, lng, person_capacity, dist, bedrooms,
            metro_dist, guest_satisfaction_overall, attr_index
        ]]

        prediction = int(model.predict(features)[0])

        return render(request, 'SVM_results.html', {
            "recommend_pred": prediction
        })

    return render(request, 'SVM_form.html')

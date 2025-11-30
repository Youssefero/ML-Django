from django.urls import path
from algoAi import views

urlpatterns = [
    path("", views.home, name="home"),   # Page d'accueil
    path("decision-tree-reg/details/", views.decisionTreeReg_details, name="decision_tree_reg_details"),
    path("decision-tree-reg/atelier/", views.decisionTreeReg_atelier, name="decision_tree_reg_atelier"),
    
    path('decisionTreeReg_tester', views.decisionTreeReg_tester, name='decisionTreeReg_tester'),
    path('decisionTreeReg_prediction', views.decisionTreeReg_prediction, name='decisionTreeReg_prediction'),
    
     
    path("svm/tester/", views.svm_tester, name="svm_tester"),
    path("svm/details/", views.svm_classification_details, name="svm_details"),
    path("svm/atelier/", views.svm_atelier, name="svm_atelier"),
    path("svm/prediction/", views.svm_prediction, name="svm_prediction"),

]

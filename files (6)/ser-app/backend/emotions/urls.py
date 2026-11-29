from django.urls import path
from . import views

urlpatterns = [
    path("health/", views.HealthView.as_view()),
    path("model-info/", views.ModelInfoView.as_view()),
    path("predict/", views.PredictView.as_view()),
    path("predictions/", views.PredictionListView.as_view()),
    path("predictions/<uuid:pk>/feedback/", views.FeedbackView.as_view()),
]

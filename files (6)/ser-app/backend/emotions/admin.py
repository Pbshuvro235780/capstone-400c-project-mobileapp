from django.contrib import admin
from .models import Prediction

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ("created_at", "predicted", "confidence", "low_confidence", "user_label", "model_version")
    list_filter = ("predicted", "low_confidence", "model_version")
    readonly_fields = [f.name for f in Prediction._meta.fields]

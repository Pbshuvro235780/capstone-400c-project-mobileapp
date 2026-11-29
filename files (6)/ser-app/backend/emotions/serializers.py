from rest_framework import serializers
from .models import Prediction, EMOTIONS

class PredictionSerializer(serializers.ModelSerializer):
    has_audio = serializers.SerializerMethodField()
    class Meta:
        model = Prediction
        fields = ["id", "created_at", "original_name", "duration_s", "predicted", "confidence",
                  "probabilities", "low_confidence", "model_version", "latency_ms",
                  "user_label", "has_audio"]
        read_only_fields = fields
    def get_has_audio(self, obj): return bool(obj.audio)

class FeedbackSerializer(serializers.Serializer):
    label = serializers.ChoiceField(choices=EMOTIONS)

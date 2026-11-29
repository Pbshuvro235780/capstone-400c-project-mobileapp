import uuid
from django.db import models

EMOTIONS = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
EMOTION_CHOICES = [(e, e) for e in EMOTIONS]


class Prediction(models.Model):
    """One analysed clip. Audio is stored only if the user explicitly consented."""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    client_id = models.CharField(max_length=64, db_index=True, blank=True)   # anonymous browser id (no login needed)

    audio = models.FileField(upload_to="clips/%Y/%m/", null=True, blank=True)
    original_name = models.CharField(max_length=255, blank=True)
    duration_s = models.FloatField()

    predicted = models.CharField(max_length=16, choices=EMOTION_CHOICES)
    confidence = models.FloatField()
    probabilities = models.JSONField()
    low_confidence = models.BooleanField(default=False)
    model_version = models.CharField(max_length=80)
    latency_ms = models.PositiveIntegerField()

    # human feedback = future training data
    user_label = models.CharField(max_length=16, choices=EMOTION_CHOICES, blank=True)
    feedback_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["client_id", "-created_at"])]

    def __str__(self):
        return f"{self.predicted} ({self.confidence:.2f}) {self.created_at:%Y-%m-%d %H:%M}"

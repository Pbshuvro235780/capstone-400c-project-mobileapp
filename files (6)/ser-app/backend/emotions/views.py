import logging, time
from django.conf import settings
from django.db import connection
from django.utils import timezone
from rest_framework import status
from rest_framework.generics import ListAPIView
from rest_framework.parsers import MultiPartParser
from rest_framework.response import Response
from rest_framework.throttling import AnonRateThrottle
from rest_framework.views import APIView

from .models import Prediction
from .serializers import PredictionSerializer, FeedbackSerializer
from .services import audio as audio_svc
from .services.predictor import get_predictor, ModelNotReady

log = logging.getLogger(__name__)


class PredictThrottle(AnonRateThrottle):
    scope = "predict"


def _client_id(request):
    return (request.headers.get("X-Client-Id") or "")[:64]


class HealthView(APIView):
    def get(self, request):
        try:
            with connection.cursor() as c: c.execute("SELECT 1")
            db = True
        except Exception:
            db = False
        try:
            p = get_predictor(); model = {"loaded": True, "version": p.version, "dummy": p.is_dummy}
        except ModelNotReady as e:
            model = {"loaded": False, "detail": str(e)}
        ok = db
        return Response({"status": "ok" if ok else "degraded", "database": db, "model": model},
                        status=200 if ok else 503)


class ModelInfoView(APIView):
    def get(self, request):
        try:
            return Response(get_predictor().info())
        except ModelNotReady as e:
            return Response({"detail": str(e)}, status=503)


class PredictView(APIView):
    parser_classes = [MultiPartParser]
    throttle_classes = [PredictThrottle]

    def post(self, request):
        f = request.FILES.get("audio")
        if f is None:
            return Response({"detail": "Send the recording as multipart field 'audio'."}, status=400)
        if f.size > settings.SER_MAX_UPLOAD_MB * 1024 * 1024:
            return Response({"detail": f"File too large (max {settings.SER_MAX_UPLOAD_MB:g} MB)."}, status=413)
        try:
            predictor = get_predictor()
        except ModelNotReady as e:
            return Response({"detail": str(e)}, status=503)

        t0 = time.perf_counter()
        raw = f.read()
        try:
            y = audio_svc.decode_to_mono16k(raw)
            dur = len(y) / audio_svc.SR
            if dur < settings.SER_MIN_SECONDS:
                raise audio_svc.AudioError(f"Recording is too short ({dur:.1f}s). Please speak for at least {settings.SER_MIN_SECONDS:g}s.")
            if dur > settings.SER_MAX_SECONDS:
                raise audio_svc.AudioError(f"Recording is too long ({dur:.0f}s). Max is {settings.SER_MAX_SECONDS:g}s.")
            y = audio_svc.preprocess(y, predictor.preprocess_cfg)
        except audio_svc.AudioError as e:
            return Response({"detail": str(e)}, status=400)

        proba = predictor.predict(y)
        top = int(proba.argmax())
        conf = float(proba[top])
        probs = {c: round(float(p), 4) for c, p in zip(predictor.classes, proba)}
        save_audio = request.data.get("save_audio", "false").lower() == "true"

        pred = Prediction(
            client_id=_client_id(request), original_name=(f.name or "")[:255], duration_s=round(dur, 2),
            predicted=predictor.classes[top], confidence=round(conf, 4), probabilities=probs,
            low_confidence=conf < (getattr(predictor, "low_conf", None) or settings.SER_LOW_CONFIDENCE), model_version=predictor.version,
            latency_ms=int((time.perf_counter() - t0) * 1000))
        if save_audio:
            from django.core.files.base import ContentFile
            pred.audio.save(f"{pred.id}.bin", ContentFile(raw), save=False)
        pred.save()
        log.info("predict %s conf=%.2f %dms", pred.predicted, conf, pred.latency_ms)
        return Response(PredictionSerializer(pred).data, status=201)


class PredictionListView(ListAPIView):
    """History is scoped to the anonymous browser id; nobody can list other people's clips."""
    serializer_class = PredictionSerializer
    def get_queryset(self):
        cid = _client_id(self.request)
        return Prediction.objects.filter(client_id=cid) if cid else Prediction.objects.none()


class FeedbackView(APIView):
    def post(self, request, pk):
        cid = _client_id(request)
        try:
            pred = Prediction.objects.get(pk=pk, client_id=cid) if cid else None
        except Prediction.DoesNotExist:
            pred = None
        if pred is None:
            return Response({"detail": "Not found."}, status=404)
        s = FeedbackSerializer(data=request.data); s.is_valid(raise_exception=True)
        pred.user_label = s.validated_data["label"]; pred.feedback_at = timezone.now()
        pred.save(update_fields=["user_label", "feedback_at"])
        return Response(PredictionSerializer(pred).data)

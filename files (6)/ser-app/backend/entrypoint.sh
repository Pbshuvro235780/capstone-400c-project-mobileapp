#!/bin/sh
set -e
python manage.py migrate --noinput
exec gunicorn config.wsgi:application \
  --bind 0.0.0.0:8000 \
  --workers "${GUNICORN_WORKERS:-1}" --threads "${GUNICORN_THREADS:-4}" \
  --timeout 180 --access-logfile -

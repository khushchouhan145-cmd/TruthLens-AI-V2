#!/bin/bash
set -e

echo "Installing dependencies..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "Collecting static files..."
python manage.py collectstatic --noinput

echo "Running migrations..."
python manage.py migrate

echo "Fetching genuine BBC News articles..."
python manage.py fetch_bbc

echo "Building RAG vector index..."
python manage.py build_index

echo "Build completed successfully!"

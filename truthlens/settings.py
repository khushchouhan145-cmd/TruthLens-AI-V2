import importlib.util
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = os.environ.get('DATA_DIR')
DATA_PATH = Path(DATA_DIR) if DATA_DIR else None
if DATA_PATH is not None:
    DATA_PATH.mkdir(parents=True, exist_ok=True)

# SECURITY WARNING: keep the secret key used in production secret!
SECRET_KEY = os.environ.get('SECRET_KEY')
if not SECRET_KEY:
    if DATA_PATH is not None:
        secret_file = DATA_PATH / '.secret_key'
        if secret_file.exists():
            SECRET_KEY = secret_file.read_text(encoding='utf-8').strip()
        else:
            SECRET_KEY = secrets.token_urlsafe(50)
            secret_file.write_text(SECRET_KEY, encoding='utf-8')
    else:
        raise ValueError('SECRET_KEY environment variable is not set')

# SECURITY WARNING: don't run with debug turned on in production!
DEBUG = os.environ.get('DEBUG', 'True').lower() in ('true', '1', 'yes')

ALLOWED_HOSTS = [
    host.strip()
    for host in os.environ.get('ALLOWED_HOSTS', 'localhost,127.0.0.1').split(',')
    if host.strip()
]
if DEBUG and '.trycloudflare.com' not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append('.trycloudflare.com')
if DATA_PATH is not None or os.environ.get('PORT'):
    for hosted_host in ('.embarko.app', '0.0.0.0', 'localhost', '127.0.0.1'):
        if hosted_host not in ALLOWED_HOSTS:
            ALLOWED_HOSTS.append(hosted_host)

CSRF_TRUSTED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get('CSRF_TRUSTED_ORIGINS', '').split(',')
    if origin.strip()
]
if DEBUG and 'https://*.trycloudflare.com' not in CSRF_TRUSTED_ORIGINS:
    CSRF_TRUSTED_ORIGINS.append('https://*.trycloudflare.com')
if (DATA_PATH is not None or os.environ.get('PORT')) and 'https://*.embarko.app' not in CSRF_TRUSTED_ORIGINS:
    CSRF_TRUSTED_ORIGINS.append('https://*.embarko.app')
# NVIDIA API settings
NVIDIA_API_KEY = os.environ.get('NVIDIA_API_KEY')
NVIDIA_BASE_URL = os.environ.get(
    'NVIDIA_BASE_URL',
    'https://integrate.api.nvidia.com/v1'
)
NVIDIA_MODEL = os.environ.get(
    'NVIDIA_MODEL',
    'nvidia/nemotron-3-ultra'
)

# Application definition
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'core',
    'news_collector',
    'news_storage',
    'rag_engine',
    'verification',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    *(
        ['whitenoise.middleware.WhiteNoiseMiddleware']
        if importlib.util.find_spec('whitenoise') is not None
        else []
    ),
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'truthlens.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'truthlens.wsgi.application'

# Database
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': (DATA_PATH / 'db.sqlite3') if DATA_PATH is not None else (BASE_DIR / 'db.sqlite3'),
    }
}

if DATA_PATH is not None:
    RAG_INDEX_DIR = Path(os.environ.get('RAG_INDEX_DIR', str(DATA_PATH / 'rag_index')))

# Password validation
AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

# Internationalization
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# Static files
STATIC_URL = 'static/'
STATICFILES_DIRS = [BASE_DIR / 'static']
STATIC_ROOT = BASE_DIR / 'staticfiles'

# Media files
MEDIA_URL = 'media/'
MEDIA_ROOT = BASE_DIR / 'media'

# Default primary key field type
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Email
EMAIL_BACKEND = 'django.core.mail.backends.console.EmailBackend'

# Logging configuration
LOG_DIR = (DATA_PATH / 'logs') if DATA_PATH is not None else (BASE_DIR / 'logs')
try:
    LOG_DIR.mkdir(exist_ok=True)
except OSError:
    pass  # Directory may already exist or be created by another process

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {process:d} {thread:d} {message}',
            'style': '{',
        },
        'simple': {
            'format': '{levelname} {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'simple',
        },
        'file': {
            'class': 'logging.FileHandler',
            'filename': LOG_DIR / 'django.log',
            'formatter': 'verbose',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'INFO',
    },
    'loggers': {
        'django': {'handlers': ['console', 'file'], 'level': 'INFO', 'propagate': False},
        'core': {'handlers': ['console', 'file'], 'level': 'DEBUG', 'propagate': False},
        'news_collector': {'handlers': ['console', 'file'], 'level': 'DEBUG', 'propagate': False},
        'news_storage': {'handlers': ['console', 'file'], 'level': 'DEBUG', 'propagate': False},
        'rag_engine': {'handlers': ['console', 'file'], 'level': 'DEBUG', 'propagate': False},
        'verification': {'handlers': ['console', 'file'], 'level': 'DEBUG', 'propagate': False},
    },
}

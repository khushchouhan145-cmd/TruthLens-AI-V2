from django.urls import path
from .views import index, VerifyClaimView

app_name = 'core'
urlpatterns = [
    path('', index, name='index'),
    path('api/verify/', VerifyClaimView.as_view(), name='verify_claim'),
]
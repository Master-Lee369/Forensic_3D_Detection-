from django.urls import path
from . import views

urlpatterns = [
    path('evidence/upload/',       views.EvidenceUploadView.as_view(), name='evidence-upload'),
    path('evidence/',              views.EvidenceListView.as_view(),   name='evidence-list'),
    path('evidence/<int:pk>/',     views.EvidenceDetailView.as_view(), name='evidence-detail'),
]
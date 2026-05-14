from django.urls import path
from . import views

urlpatterns = [
    path('reconstruct/',           views.ReconstructView.as_view(),         name='reconstruct'),
    path('reconstructions/',       views.ReconstructionListView.as_view(),   name='reconstruction-list'),
]
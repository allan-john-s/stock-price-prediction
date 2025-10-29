from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('api/predict/', views.predict_price, name='predict_price'),
    path('api/dataset-info/', views.get_dataset_info, name='dataset_info'),
]

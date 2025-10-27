from django.urls import path, include
from . import views

urlpatterns =[
    path('search/<str:message>/', views.MyCustomAPIView.as_view(), name='rag_api')
]
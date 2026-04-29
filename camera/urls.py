from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import InspectionRecordViewSet
from . import views
from django.views.static import serve
from django.conf import settings
from django.conf.urls.static import static
router = DefaultRouter()
router.register(r"inspection-records", InspectionRecordViewSet, basename="inspection-record")

urlpatterns = [
    path("", include(router.urls)),
    path('run-demo/', views.run_demo_script, name='run_demo'),
    # path('images/<str:image_name>/', serve, {'document_root': settings.STATICFILES_DIRS[0]}),
    path('copy-images/', views.copy_images, name='copy_images'),
]

# 开发环境下启用静态文件服务（生产环境需禁用）
if settings.DEBUG:
    # 静态文件服务（CSS, JavaScript, Images）
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)

    # 媒体文件服务（用户上传的文件）
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)



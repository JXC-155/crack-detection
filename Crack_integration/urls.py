"""
URL configuration for Crack_integration project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
import os
# from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
urlpatterns = [
    #    path("admin/", admin.site.urls),
    path('camera/', include("camera.urls"))
]
# urls.py

from django.urls import path


# 开发环境下添加额外静态路径
if settings.DEBUG:
    # 添加 /static/ 路由（自动映射所有STATICFILES_DIRS目录）
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

    # 单独添加 /Test_data/HH/ 路由
    urlpatterns += static(
        '/Test_data/HH/',
        document_root=os.path.join(settings.BASE_DIR, 'Test_data/HH')
    )